// New fluid driver. The original GPU CG implementation is included unchanged.
#include "smoke_cg_adapter.cuh"
#include "smoke_core.cuh"
#include "smoke_render.cuh"
#include <chrono>
#include <map>
#include <sstream>

namespace smoke {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
template<class T> void write_binary(const fs::path& path,const T* data,size_t count){
    std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(data),count*sizeof(T));
    if(!f)throw std::runtime_error("cannot write "+path.string());
}
template<class T> void write_device(const fs::path& path,const T* data,size_t count){
    std::vector<T> host(count);CK(cudaMemcpy(host.data(),data,count*sizeof(T),cudaMemcpyDeviceToHost));write_binary(path,host.data(),count);
}
struct Simulation {
    Grid grid; Fields fields; GpuContext context;
    CSR matrix;std::vector<int> rows; DeviceMatrix device_matrix;
    double *rhs=nullptr,*pressure=nullptr,*host_pressure=nullptr;
    Metrics *device_metrics=nullptr;
    int blocks=1;
    explicit Simulation(int nx):grid(nx),fields(grid){
        CK(cudaGetDevice(&context.dev));CK(cudaDeviceGetAttribute(&context.sms,cudaDevAttrMultiProcessorCount,context.dev));
        CK(cudaStreamCreateWithFlags(&context.st,cudaStreamNonBlocking));
        CKS(cusparseCreate(&context.sp));CKS(cusparseSetStream(context.sp,context.st));
        blocks=std::max(1,context.sms*8);
        matrix=pressure_matrix(grid);rows.resize(size_t(grid.n)+1);
        for(int i=0;i<=grid.n;++i)rows[i]=int(matrix.rp[i]);
        device_matrix=upload_matrix(matrix,rows,context.st,context.dev);
        rhs=device_alloc<double>(grid.n);pressure=device_alloc<double>(grid.n);
        CK(cudaMallocHost(&host_pressure,size_t(grid.n)*sizeof(double)));
        device_metrics=device_alloc<Metrics>(1);
    }
    ~Simulation(){
        cudaStreamSynchronize(context.st);free_matrix(device_matrix);cudaFree(rhs);cudaFree(pressure);
        cudaFreeHost(host_pressure);cudaFree(device_metrics);cusparseDestroy(context.sp);cudaStreamDestroy(context.st);
    }
    Metrics measure(){
        CK(cudaMemsetAsync(device_metrics,0,sizeof(Metrics),context.st));
        metrics<<<blocks,BLOCK,0,context.st>>>(grid,fields.u[0],fields.u[1],fields.u[2],fields.rho,fields.heat,device_metrics);
        Metrics result{};CK(cudaMemcpyAsync(&result,device_metrics,sizeof result,cudaMemcpyDeviceToHost,context.st));
        CK(cudaStreamSynchronize(context.st));if(result.bad)throw std::runtime_error("nonfinite velocity/scalar or negative smoke/temperature");
        return result;
    }
    void advect(float dt){
        for(int c=0;c<3;++c)advect_face<<<blocks,BLOCK,0,context.st>>>(grid,c,fields.u[0],fields.u[1],fields.u[2],fields.u[c],fields.next_u[c],dt);
        advect_scalar<<<blocks,BLOCK,0,context.st>>>(grid,fields.u[0],fields.u[1],fields.u[2],fields.rho,fields.next_rho,dt,.025f);
        advect_scalar<<<blocks,BLOCK,0,context.st>>>(grid,fields.u[0],fields.u[1],fields.u[2],fields.heat,fields.next_heat,dt,.20f);
        for(int c=0;c<3;++c)std::swap(fields.u[c],fields.next_u[c]);
        std::swap(fields.rho,fields.next_rho);std::swap(fields.heat,fields.next_heat);
    }
    void sources(float dt,float t,int seed){
        inject<<<blocks,BLOCK,0,context.st>>>(grid,fields.rho,fields.heat,dt,t,seed);
        for(int c=0;c<3;++c)force<<<blocks,BLOCK,0,context.st>>>(grid,c,fields.u[c],fields.rho,fields.heat,dt,t,seed);
    }
    struct Projection { SolveResult cg; Metrics before{},after{};double wall_ms=0,h2d_ms=0,correction_ms=0; };
    Projection project(float dt){
        Projection result;result.before=measure();
        if(result.before.div2==0){result.after=result.before;return result;}
        pressure_rhs<<<blocks,BLOCK,0,context.st>>>(grid,fields.u[0],fields.u[1],fields.u[2],rhs,dt);
        CK(cudaStreamSynchronize(context.st));
        auto start=Clock::now();
        result.cg=solve_on_gpu<true>(context,device_matrix,rhs,host_pressure,2000,1e-6);
        result.wall_ms=seconds(start)*1000;
        if(!std::isfinite(result.cg.gpu_rel_res)||result.cg.gpu_rel_res>2e-6)
            throw std::runtime_error("pressure CG did not converge to its required tolerance");
        cudaEvent_t begin,end;CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));
        CK(cudaEventRecord(begin,context.st));
        CK(cudaMemcpyAsync(pressure,host_pressure,size_t(grid.n)*sizeof(double),cudaMemcpyHostToDevice,context.st));
        CK(cudaEventRecord(end,context.st));CK(cudaEventSynchronize(end));result.h2d_ms=ms_between(begin,end);
        CK(cudaEventRecord(begin,context.st));
        for(int c=0;c<3;++c)correct<<<blocks,BLOCK,0,context.st>>>(grid,c,fields.u[c],pressure,dt);
        CK(cudaEventRecord(end,context.st));CK(cudaEventSynchronize(end));result.correction_ms=ms_between(begin,end);
        cudaEventDestroy(begin);cudaEventDestroy(end);
        result.after=measure();
        double before_rms=std::sqrt(result.before.div2/grid.n),after_rms=std::sqrt(result.after.div2/grid.n);
        // Float32 velocity storage sets an absolute roundoff floor. CG itself
        // still solves the double-precision pressure equation to 1e-6.
        double allowance=1e-3*before_rms+32.*std::numeric_limits<float>::epsilon()*std::max(1.f,result.after.rate);
        if(after_rms>allowance)throw std::runtime_error("pressure projection failed the divergence check");
        return result;
    }
};

void render_image(Grid grid,const float* density,cudaStream_t stream,const fs::path& path,int width,int height,float az,float el){
    unsigned char* pixels=device_alloc<unsigned char>(size_t(width)*height*3);
    raymarch<<<256,BLOCK,0,stream>>>(grid,density,pixels,width,height,az,el);
    CK(cudaStreamSynchronize(stream));write_device(path,pixels,size_t(width)*height*3);cudaFree(pixels);
}
struct Snapshots {
    fs::path out; Grid compact; int width,height,index=0; float az,el; double last_time=-1; std::ofstream listing;
    explicit Snapshots(const fs::path& dir,Grid grid,int w,int h,float a,float e):out(dir),
        compact(std::min(grid.nx,80)),width(w),height(h),az(a),el(e){
        fs::create_directories(out/"raw");listing.open(out/"frames.csv");
        listing<<"frame,time,step,volume,rgb\n";
    }
    double save(Simulation& sim,double time,int step){
        auto start=Clock::now();last_time=time;char stem[40];std::snprintf(stem,sizeof stem,"frame_%04d",index++);
        std::string volume=std::string(stem)+".f32",image=std::string(stem)+".rgb";
        float* data=device_alloc<float>(compact.n);
        compact_density<<<sim.blocks,BLOCK,0,sim.context.st>>>(sim.grid,sim.fields.rho,compact,data);
        CK(cudaStreamSynchronize(sim.context.st));write_device(out/"raw"/volume,data,compact.n);cudaFree(data);
        render_image(sim.grid,sim.fields.rho,sim.context.st,out/"raw"/image,width,height,az,el);
        listing<<index-1<<","<<std::setprecision(12)<<time<<","<<step<<",raw/"<<volume<<",raw/"<<image<<"\n";listing.flush();
        return seconds(start)*1000;
    }
};

void config(const fs::path& out,Grid grid,Grid compact,int width,int height,int seed,double duration,float az,float el){
    std::ofstream f(out/"config.json");
    cudaDeviceProp gpu{};CK(cudaGetDeviceProperties(&gpu,0));
    f<<"{\n\"schema\":1,\"nx\":"<<grid.nx<<",\"ny\":"<<grid.ny<<",\"nz\":"<<grid.nz
     <<",\"compact_nx\":"<<compact.nx<<",\"compact_ny\":"<<compact.ny<<",\"compact_nz\":"<<compact.nz
     <<",\"width\":"<<width<<",\"height\":"<<height<<",\"seed\":"<<seed<<",\"duration\":"<<duration
     <<",\"azimuth\":"<<az<<",\"elevation\":"<<el<<",\"gpu\":\""<<gpu.name<<"\",\"unknowns\":"<<grid.n
     <<",\"cg_tolerance\":1e-6,\"max_cg_iterations\":2000,\"dt_max\":0.01,\"frame_interval\":0.05,"
       "\"domain\":[1,1.6,1],\"units\":\"dimensionless\",\"boundary\":\"solid sides/bottom, pressure-zero open top\","
       "\"model\":\"inviscid Boussinesq, staggered MAC, midpoint semi-Lagrangian advection\","
       "\"physics\":{\"buoyancy_heat\":2,\"buoyancy_density\":-0.05,\"heat_decay\":0.20,\"smoke_decay\":0.025,"
       "\"source_density_rate\":10,\"source_heat_rate\":6,\"source_radial_scale\":0.065,\"source_vertical_scale\":0.035,"
       "\"source_center_y\":0.10,\"source_exponent\":-2,\"source_period\":1.6,\"source_min_intensity\":0.15,"
       "\"source_wobble\":0.035,\"horizontal_force_amplitude\":0.25},"
       "\"cg_event_timing_note\":\"Original CUDA event measurements; host wall timings are recorded separately.\"}\n";
    if(!f)throw std::runtime_error("cannot write configuration");
}

void run(const fs::path& out,int nx,double duration,double budget,int pilot_steps,int max_steps,int seed,int width,int height,float az,float el){
    auto start=Clock::now();
    if(fs::exists(out))throw std::runtime_error("output directory already exists: "+out.string());
    fs::create_directories(out);
    size_t free_bytes=0,total_bytes=0;CK(cudaMemGetInfo(&free_bytes,&total_bytes));
    Grid grid(nx);
    // Includes velocity/scalar ping-pong buffers, pressure CSR/CG workspace,
    // cuSPARSE temporary storage and rendering headroom. Check before allocation.
    if(double(grid.n)*400.+256.*1024*1024>double(free_bytes)*.8)
        throw std::runtime_error("insufficient free GPU memory for conservative smoke allocation estimate");
    Simulation sim(nx);Snapshots frames(out,sim.grid,width,height,az,el);
    config(out,sim.grid,frames.compact,width,height,seed,duration,az,el);
    std::ofstream log(out/"steps.csv");
    log<<"step,time,dt,iterations,cg_residual,div_before_rms,div_after_rms,cfl,max_density,max_temperature,fluid_ms,cg_solve_ms,cg_setup_ms,cg_call_wall_ms,pressure_d2h_ms,pressure_h2d_ms,correction_ms,step_wall_ms\n";
    double time=0,frame_time=.05,solve_ms=0,setup_ms=0,call_ms=0,d2h_ms=0,h2d_ms=0,fluid_ms=0,correction_ms=0,frame_ms=0;
    double worst_div=0,worst_residual=0,max_cfl=0;long long iterations=0;int step=0;
    std::string status="complete";
    Metrics state=sim.measure();
    if(!pilot_steps)frame_ms+=frames.save(sim,0,0);
    std::cout<<"Smoke grid: "<<grid.nx<<" x "<<grid.ny<<" x "<<grid.nz<<" = "<<grid.n<<" pressure unknowns; "<<sim.matrix.nnz<<" nonzeros\n"<<std::flush;
    while(time<duration-1e-8){
        if(seconds(start)>budget){status="budget_exhausted";break;}
        if(step>=max_steps){status="step_limit";break;}
        if(pilot_steps&&step>=pilot_steps){status="pilot";break;}
        double speed=state.rate*grid.h;
        double cfl_dt=2.*grid.h/(speed+std::sqrt(speed*speed+12.*grid.h));
        float dt=float(std::min({.01,cfl_dt,duration-time,pilot_steps?.01:frame_time-time}));
        if(!std::isfinite(dt)||dt<1e-8f)throw std::runtime_error("time step became nonfinite or too small");
        auto step_start=Clock::now(),fluid_start=Clock::now();
        sim.advect(dt);sim.sources(dt,float(time),seed);CK(cudaStreamSynchronize(sim.context.st));
        double update_ms=seconds(fluid_start)*1000;
        auto projected=sim.project(dt);state=projected.after;
        time+=dt;++step;
        double step_wall=seconds(step_start)*1000;
        double before=std::sqrt(projected.before.div2/grid.n),after=std::sqrt(state.div2/grid.n);
        if(state.rate*dt>2.f)throw std::runtime_error("post-step CFL exceeded the safety bound of 2");
        solve_ms+=projected.cg.solve_ms;setup_ms+=projected.cg.setup_ms;call_ms+=projected.wall_ms;
        d2h_ms+=projected.cg.d2h_ms;h2d_ms+=projected.h2d_ms;fluid_ms+=update_ms;correction_ms+=projected.correction_ms;
        iterations+=projected.cg.iterations;worst_div=std::max(worst_div,after);worst_residual=std::max(worst_residual,projected.cg.gpu_rel_res);
        max_cfl=std::max(max_cfl,double(state.rate*dt));
        log<<std::setprecision(12)<<step<<","<<time<<","<<dt<<","<<projected.cg.iterations<<","<<projected.cg.gpu_rel_res<<","<<before<<","<<after
           <<","<<state.rate*dt<<","<<state.max_rho<<","<<state.max_heat<<","<<update_ms<<","<<projected.cg.solve_ms<<","<<projected.cg.setup_ms
           <<","<<projected.wall_ms<<","<<projected.cg.d2h_ms<<","<<projected.h2d_ms<<","<<projected.correction_ms<<","<<step_wall<<"\n";
        if(!pilot_steps&&time>=frame_time-1e-7){frame_ms+=frames.save(sim,time,step);frame_time+=.05;}
        if(step%10==0){log.flush();std::cout<<"Step "<<step<<" time="<<time<<" dt="<<dt<<" CG="<<projected.cg.iterations
            <<" div="<<after<<" elapsed="<<seconds(start)<<" s\n"<<std::flush;}
    }
    if(!pilot_steps&&time>frames.last_time+1e-7)frame_ms+=frames.save(sim,time,step);
    if(pilot_steps&&status=="complete")status="pilot";
    std::ofstream summary(out/"summary.json");
    summary<<std::setprecision(12)<<"{\"status\":\""<<status<<"\",\"completed\":"<<(status=="complete"?"true":"false")
      <<",\"steps\":"<<step<<",\"simulation_time\":"<<time<<",\"wall_seconds\":"<<seconds(start)<<",\"frames\":"<<frames.index
      <<",\"iterations\":"<<iterations<<",\"cg_solve_ms\":"<<solve_ms<<",\"cg_setup_ms\":"<<setup_ms<<",\"cg_call_wall_ms\":"<<call_ms
      <<",\"pressure_d2h_ms\":"<<d2h_ms<<",\"pressure_h2d_ms\":"<<h2d_ms<<",\"fluid_ms\":"<<fluid_ms<<",\"correction_ms\":"<<correction_ms
      <<",\"render_and_snapshot_ms\":"<<frame_ms<<",\"pressure_transfer_bytes\":"<<2LL*grid.n*8*step
      <<",\"max_divergence_rms\":"<<worst_div<<",\"max_cg_relative_residual\":"<<worst_residual<<",\"max_cfl\":"<<max_cfl<<"}\n";
    if(!summary||!log)throw std::runtime_error("failed writing diagnostics");
    std::cout<<"Simulation status: "<<status<<"; outputs: "<<out<<"\n"<<std::flush;
}

void self_test(const fs::path& out){
    if(fs::exists(out))throw std::runtime_error("self-test output already exists");fs::create_directories(out);
    Simulation sim(10);Grid g=sim.grid;
    render_image(g,sim.fields.rho,sim.context.st,out/"blank.rgb",640,640,35,12);
    auto zero=sim.project(.1f);
    if(zero.after.div2!=0||zero.cg.iterations!=0)throw std::runtime_error("zero-flow check failed");
    for(int c=0;c<3;++c){
        std::vector<float> values(g.count(c));int sx=g.nx+(c==0),sy=g.ny+(c==1);
        for(size_t i=0;i<values.size();++i){int x=i%sx,y=(i/sx)%sy,z=i/(sx*sy);
            float a=(x+(c==0?0.f:.5f))*g.h,b=(y+(c==1?0.f:.5f))*g.h,d=(z+(c==2?0.f:.5f))*g.h;
            values[i]=c==0?.2f*sinf(3.14159265f*a)*cosf(2.f*b):c==1?.15f*sinf(b)*cosf(2.f*d):.1f*sinf(3.14159265f*d)*cosf(3.f*a);
            if((c==0&&(x==0||x==g.nx))||(c==1&&y==0)||(c==2&&(z==0||z==g.nz)))values[i]=0;
        }
        CK(cudaMemcpy(sim.fields.u[c],values.data(),values.size()*4,cudaMemcpyHostToDevice));
        write_binary(out/("velocity_before_"+std::to_string(c)+".f32"),values.data(),values.size());
    }
    auto result=sim.project(.1f);
    write_device(out/"rhs.f64",sim.rhs,g.n);write_binary(out/"pressure.f64",sim.host_pressure,g.n);
    for(int c=0;c<3;++c)write_device(out/("velocity_after_"+std::to_string(c)+".f32"),sim.fields.u[c],g.count(c));
    std::ofstream matrix(out/"pressure.mtx");matrix<<"%%MatrixMarket matrix coordinate real general\n"<<g.n<<" "<<g.n<<" "<<sim.matrix.nnz<<"\n"<<std::setprecision(17);
    for(int i=0;i<g.n;++i)for(long long k=sim.matrix.rp[i];k<sim.matrix.rp[i+1];++k)matrix<<i+1<<" "<<sim.matrix.ci[k]+1<<" "<<sim.matrix.val[k]<<"\n";
    std::vector<float> scalar(g.n),constant(g.n,.4f);
    for(int i=0;i<g.n;++i){float x=(i%g.nx+.5f)*g.h-.35f,y=((i/g.nx)%g.ny+.5f)*g.h-.8f,z=(i/(g.nx*g.ny)+.5f)*g.h-.5f;
        scalar[i]=expf(-(x*x+y*y+z*z)/.04f);}
    for(int c=0;c<3;++c){std::vector<float> vel(g.count(c),c==0?.2f:0.f);CK(cudaMemcpy(sim.fields.u[c],vel.data(),vel.size()*4,cudaMemcpyHostToDevice));}
    CK(cudaMemcpy(sim.fields.rho,scalar.data(),g.n*4,cudaMemcpyHostToDevice));
    render_image(g,sim.fields.rho,sim.context.st,out/"blob.rgb",640,640,35,12);
    CK(cudaMemcpy(sim.fields.heat,constant.data(),g.n*4,cudaMemcpyHostToDevice));
    advect_scalar<<<sim.blocks,BLOCK,0,sim.context.st>>>(g,sim.fields.u[0],sim.fields.u[1],sim.fields.u[2],sim.fields.rho,sim.fields.next_rho,.1f,0);
    advect_scalar<<<sim.blocks,BLOCK,0,sim.context.st>>>(g,sim.fields.u[0],sim.fields.u[1],sim.fields.u[2],sim.fields.heat,sim.fields.next_heat,.1f,0);
    CK(cudaStreamSynchronize(sim.context.st));
    write_binary(out/"scalar_before.f32",scalar.data(),scalar.size());write_device(out/"scalar_after.f32",sim.fields.next_rho,g.n);
    write_device(out/"constant_after.f32",sim.fields.next_heat,g.n);
    for(int repeat=0;repeat<3;++repeat){
        CK(cudaMemsetAsync(sim.fields.next_rho,0,g.n*4,sim.context.st));
        CK(cudaMemsetAsync(sim.fields.next_heat,0,g.n*4,sim.context.st));
        inject<<<sim.blocks,BLOCK,0,sim.context.st>>>(g,sim.fields.next_rho,sim.fields.next_heat,.01f,.25f,repeat==2?380:379);
        CK(cudaStreamSynchronize(sim.context.st));
        write_device(out/("source_"+std::to_string(repeat)+".f32"),sim.fields.next_rho,g.n);
    }
    std::ofstream info(out/"test.json");info<<"{\"nx\":10,\"ny\":16,\"nz\":10,\"h\":"<<std::setprecision(12)<<g.h
      <<",\"dt\":0.1,\"zero_flow_passed\":true,\"cg_residual\":"<<result.cg.gpu_rel_res
      <<",\"div_before_rms\":"<<std::sqrt(result.before.div2/g.n)<<",\"div_after_rms\":"<<std::sqrt(result.after.div2/g.n)<<"}\n";
    std::cout<<"GPU self-test outputs: "<<out<<"\n";
}
} // namespace smoke

int main(int argc,char** argv){
    try{
        std::map<std::string,std::string> options;
        for(int i=1;i<argc;i+=2){if(i+1>=argc)throw std::runtime_error("every option requires a value");options[argv[i]]=argv[i+1];}
        auto value=[&](const std::string& key,const std::string& fallback){return options.count(key)?options[key]:fallback;};
        const std::vector<std::string> allowed={"--self-test","--nx","--duration","--budget","--pilot-steps","--max-steps","--seed","--width","--height","--azimuth","--elevation","--out","--render-volume","--image"};
        for(const auto& entry:options)if(std::find(allowed.begin(),allowed.end(),entry.first)==allowed.end())throw std::runtime_error("unknown option: "+entry.first);
        int nx=std::stoi(value("--nx","160")),width=std::stoi(value("--width","640")),height=std::stoi(value("--height","640"));
        double duration=std::stod(value("--duration","6")),budget=std::stod(value("--budget","1500"));
        float az=std::stof(value("--azimuth","35")),el=std::stof(value("--elevation","12"));
        int pilot=std::stoi(value("--pilot-steps","0")),max_steps=std::stoi(value("--max-steps","4000")),seed=std::stoi(value("--seed","379"));
        if(nx<10||nx>320||nx%5||width<64||width>1920||height<64||height>1920||!std::isfinite(duration)||duration<=0||
           !std::isfinite(budget)||budget<=0||!std::isfinite(az)||!std::isfinite(el)||fabs(el)>80||pilot<0||max_steps<1)
            throw std::runtime_error("invalid options: nx=10..320 divisible by 5, image=64..1920, positive duration/budget, elevation=-80..80");
        CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        if(options.count("--self-test")){smoke::self_test(options["--self-test"]);return 0;}
        if(options.count("--render-volume")){
            smoke::Grid grid(nx);std::vector<float> density(grid.n);
            fs::path source=options["--render-volume"],image=value("--image","smoke.rgb");
            if(fs::exists(image)||fs::file_size(source)!=density.size()*4)throw std::runtime_error("image exists or volume size is incorrect");
            std::ifstream f(source,std::ios::binary);f.read(reinterpret_cast<char*>(density.data()),density.size()*4);
            for(float r:density)if(!std::isfinite(r)||r<0)throw std::runtime_error("invalid smoke density");
            float* device=smoke::device_alloc<float>(grid.n);CK(cudaMemcpy(device,density.data(),density.size()*4,cudaMemcpyHostToDevice));
            smoke::render_image(grid,device,0,image,width,height,az,el);cudaFree(device);return 0;
        }
        smoke::run(value("--out","viz_out/smoke/manual"),nx,duration,budget,pilot,max_steps,seed,width,height,az,el);
        return 0;
    }catch(const std::exception& error){std::cerr<<"Smoke error: "<<error.what()<<"\n";return 1;}
}
