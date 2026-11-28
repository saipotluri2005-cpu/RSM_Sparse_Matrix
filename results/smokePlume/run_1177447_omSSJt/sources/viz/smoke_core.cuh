#pragma once
#include <limits>
#include <stdexcept>
#include <utility>

namespace smoke {
struct Grid {
    int nx, ny, nz, n;
    float h, ly;
    explicit Grid(int x): nx(x), ny(x*8/5), nz(x), n(nx*ny*nz), h(1.0f/x), ly(1.6f) {}
    __host__ __device__ int cell(int x,int y,int z) const { return x+nx*(y+ny*z); }
    __host__ __device__ int face(int x,int y,int z,int c) const {
        return x+(nx+(c==0))*(y+(ny+(c==1))*z);
    }
    int count(int c) const { return (nx+(c==0))*(ny+(c==1))*(nz+(c==2)); }
};
template<class T> T* device_alloc(size_t n) {
    T* p=nullptr; CK(cudaMalloc(&p,n*sizeof(T))); return p;
}
struct Fields {
    Grid g;
    float *u[3]{}, *next_u[3]{}, *rho{}, *next_rho{}, *heat{}, *next_heat{};
    explicit Fields(Grid grid):g(grid) {
        for(int c=0;c<3;++c){ u[c]=device_alloc<float>(g.count(c)); next_u[c]=device_alloc<float>(g.count(c)); }
        rho=device_alloc<float>(g.n); next_rho=device_alloc<float>(g.n);
        heat=device_alloc<float>(g.n); next_heat=device_alloc<float>(g.n);
        for(int c=0;c<3;++c){CK(cudaMemset(u[c],0,g.count(c)*sizeof(float)));CK(cudaMemset(next_u[c],0,g.count(c)*sizeof(float)));}
        for(float* p:{rho,next_rho,heat,next_heat})CK(cudaMemset(p,0,g.n*sizeof(float)));
        // Initialization uses the default stream; the simulation uses a
        // nonblocking stream, so finish initialization before starting it.
        CK(cudaDeviceSynchronize());
    }
    Fields(const Fields&)=delete;
    ~Fields(){ for(int c=0;c<3;++c){cudaFree(u[c]);cudaFree(next_u[c]);}
        cudaFree(rho);cudaFree(next_rho);cudaFree(heat);cudaFree(next_heat); }
};
__device__ float lerp(float a,float b,float t){return a+(b-a)*t;}
__device__ float sample(const float* a,Grid g,float3 p,int c=-1) {
    const int sx=g.nx+(c==0), sy=g.ny+(c==1), sz=g.nz+(c==2);
    float x=p.x/g.h-(c==0?0.f:.5f), y=p.y/g.h-(c==1?0.f:.5f), z=p.z/g.h-(c==2?0.f:.5f);
    x=fminf(fmaxf(x,0.f),float(sx-1)); y=fminf(fmaxf(y,0.f),float(sy-1)); z=fminf(fmaxf(z,0.f),float(sz-1));
    int i=int(x),j=int(y),k=int(z),i1=min(i+1,sx-1),j1=min(j+1,sy-1),k1=min(k+1,sz-1);
    float tx=x-i,ty=y-j,tz=z-k;
    return lerp(lerp(lerp(a[i+sx*(j+sy*k)],a[i1+sx*(j+sy*k)],tx),
                     lerp(a[i+sx*(j1+sy*k)],a[i1+sx*(j1+sy*k)],tx),ty),
                lerp(lerp(a[i+sx*(j+sy*k1)],a[i1+sx*(j+sy*k1)],tx),
                     lerp(a[i+sx*(j1+sy*k1)],a[i1+sx*(j1+sy*k1)],tx),ty),tz);
}
__device__ float3 velocity(const float* u,const float* v,const float* w,Grid g,float3 p) {
    return make_float3(sample(u,g,p,0),sample(v,g,p,1),sample(w,g,p,2));
}
__device__ float3 trace(const float* u,const float* v,const float* w,Grid g,float3 p,float dt) {
    float3 a=velocity(u,v,w,g,p);
    float3 mid=make_float3(p.x-.5f*dt*a.x,p.y-.5f*dt*a.y,p.z-.5f*dt*a.z);
    float3 b=velocity(u,v,w,g,mid);
    return make_float3(p.x-dt*b.x,p.y-dt*b.y,p.z-dt*b.z);
}
__global__ void advect_face(Grid g,int c,const float* u,const float* v,const float* w,const float* old,float* out,float dt) {
    int sx=g.nx+(c==0),sy=g.ny+(c==1),sz=g.nz+(c==2);
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<sx*sy*sz;i+=blockDim.x*gridDim.x){
        int x=i%sx,y=(i/sx)%sy,z=i/(sx*sy);
        bool wall=(c==0&&(x==0||x==g.nx))||(c==1&&y==0)||(c==2&&(z==0||z==g.nz));
        float3 p=make_float3((x+(c==0?0.f:.5f))*g.h,(y+(c==1?0.f:.5f))*g.h,(z+(c==2?0.f:.5f))*g.h);
        out[i]=wall?0.f:sample(old,g,trace(u,v,w,g,p,dt),c);
    }
}
__global__ void advect_scalar(Grid g,const float* u,const float* v,const float* w,const float* old,float* out,float dt,float decay) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<g.n;i+=blockDim.x*gridDim.x){
        int x=i%g.nx,y=(i/g.nx)%g.ny,z=i/(g.nx*g.ny);
        float3 p=trace(u,v,w,g,make_float3((x+.5f)*g.h,(y+.5f)*g.h,(z+.5f)*g.h),dt);
        out[i]=p.y>g.ly?0.f:fmaxf(0.f,sample(old,g,p)*expf(-decay*dt));
    }
}
__global__ void inject(Grid g,float* rho,float* heat,float dt,float time,int seed) {
    float phase=float(seed%997)*.017f;
    float center_x=.5f+.035f*sinf(2.1f*time+phase),center_z=.5f+.035f*cosf(1.7f*time+phase);
    float wave=.5f+.5f*sinf(3.926990817f*time+phase);
    float intensity=.15f+.85f*wave*wave;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<g.n;i+=blockDim.x*gridDim.x){
        float x=(i%g.nx+.5f)*g.h-center_x,y=((i/g.nx)%g.ny+.5f)*g.h-.10f,z=(i/(g.nx*g.ny)+.5f)*g.h-center_z;
        float r=(x*x+z*z)/(.065f*.065f)+y*y/(.035f*.035f);
        if(r<9.f){float s=intensity*expf(-2.f*r);rho[i]=fminf(1.f,rho[i]+10.f*dt*s);heat[i]=fminf(1.f,heat[i]+6.f*dt*s);}
    }
}
__global__ void force(Grid g,int c,float* vel,const float* rho,const float* heat,float dt,float time,int seed) {
    int sx=g.nx+(c==0),sy=g.ny+(c==1),sz=g.nz+(c==2);
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<sx*sy*sz;i+=blockDim.x*gridDim.x){
        int x=i%sx,y=(i/sx)%sy,z=i/(sx*sy);
        if((c==0&&(x==0||x==g.nx))||(c==1&&y==0)||(c==2&&(z==0||z==g.nz))){vel[i]=0;continue;}
        float3 p=make_float3((x+(c==0?0.f:.5f))*g.h,(y+(c==1?0.f:.5f))*g.h,(z+(c==2?0.f:.5f))*g.h);
        float a=0;
        if(c==1) a=2.f*sample(heat,g,p)-.05f*sample(rho,g,p);
        else {
            float r=((p.x-.5f)*(p.x-.5f)+(p.z-.5f)*(p.z-.5f))/ .012f+(p.y-.15f)*(p.y-.15f)/.016f;
            a=.25f*expf(-r)*sinf(2.3f*time+float(seed%997)*.017f+float(c)*1.9f+14.f*p.y);
        }
        vel[i]+=dt*a;
    }
}
__device__ float divergence(Grid g,int x,int y,int z,const float* u,const float* v,const float* w) {
    return (u[g.face(x+1,y,z,0)]-u[g.face(x,y,z,0)]+v[g.face(x,y+1,z,1)]-v[g.face(x,y,z,1)]
            +w[g.face(x,y,z+1,2)]-w[g.face(x,y,z,2)])/g.h;
}
__global__ void pressure_rhs(Grid g,const float* u,const float* v,const float* w,double* b,float dt) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<g.n;i+=blockDim.x*gridDim.x)
        b[i]=-double(divergence(g,i%g.nx,(i/g.nx)%g.ny,i/(g.nx*g.ny),u,v,w))/dt;
}
__global__ void correct(Grid g,int c,float* u,const double* p,float dt) {
    int sx=g.nx+(c==0),sy=g.ny+(c==1),sz=g.nz+(c==2);
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<sx*sy*sz;i+=blockDim.x*gridDim.x){
        int x=i%sx,y=(i/sx)%sy,z=i/(sx*sy);
        if((c==0&&(x==0||x==g.nx))||(c==1&&y==0)||(c==2&&(z==0||z==g.nz))){u[i]=0;continue;}
        double grad;
        if(c==1&&y==g.ny) grad=-2.*p[g.cell(x,y-1,z)]/g.h;
        else {
            int right=g.cell(x,y,z),left=g.cell(x-(c==0),y-(c==1),z-(c==2));
            grad=(p[right]-p[left])/g.h;
        }
        u[i]=float(double(u[i])-double(dt)*grad);
    }
}
struct Metrics { double div2; float rate,max_rho,max_heat; int bad; };
__global__ void metrics(Grid g,const float* u,const float* v,const float* w,const float* rho,const float* heat,Metrics* m) {
    double sum=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<g.n;i+=blockDim.x*gridDim.x){
        int x=i%g.nx,y=(i/g.nx)%g.ny,z=i/(g.nx*g.ny);
        float a=u[g.face(x,y,z,0)],b=u[g.face(x+1,y,z,0)],c=v[g.face(x,y,z,1)],d=v[g.face(x,y+1,z,1)],
              e=w[g.face(x,y,z,2)],f=w[g.face(x,y,z+1,2)];
        float div=divergence(g,x,y,z,u,v,w);
        float rate=(fmaxf(fabsf(a),fabsf(b))+fmaxf(fabsf(c),fabsf(d))+fmaxf(fabsf(e),fabsf(f)))/g.h;
        if(!isfinite(a)||!isfinite(b)||!isfinite(c)||!isfinite(d)||!isfinite(e)||!isfinite(f)||
           !isfinite(rho[i])||!isfinite(heat[i])||rho[i]<-1e-6f||heat[i]<-1e-6f||!isfinite(div)) atomicExch(&m->bad,1);
        atomicMax(reinterpret_cast<int*>(&m->rate),__float_as_int(rate));
        atomicMax(reinterpret_cast<int*>(&m->max_rho),__float_as_int(fmaxf(0.f,rho[i])));
        atomicMax(reinterpret_cast<int*>(&m->max_heat),__float_as_int(fmaxf(0.f,heat[i])));
        sum+=double(div)*div;
    }
    block_add(sum,&m->div2);
}
inline CSR pressure_matrix(Grid g) {
    CSR A; A.n=g.n; A.rp=alloc_buf<long long>(size_t(g.n)+1);
    long long count=0;
    for(int z=0;z<g.nz;++z)for(int y=0;y<g.ny;++y)for(int x=0;x<g.nx;++x){
        int i=g.cell(x,y,z);A.rp[i]=count;
        count+=1+(x>0)+(x+1<g.nx)+(y>0)+(y+1<g.ny)+(z>0)+(z+1<g.nz);
    }
    if(count>std::numeric_limits<int>::max())throw std::runtime_error("pressure CSR exceeds 32-bit indexing");
    A.rp[g.n]=count;A.nnz=count;A.ci=alloc_buf<int>(count);A.val=alloc_buf<double>(count);
    const double scale=1./(double(g.h)*g.h);
#pragma omp parallel for schedule(static)
    for(int i=0;i<g.n;++i){
        int x=i%g.nx,y=(i/g.nx)%g.ny,z=i/(g.nx*g.ny),nn=0;
        std::pair<int,double> row[7];double diagonal=(y==g.ny-1?2.:0.);
        auto add=[&](bool exists,int j){if(exists){row[nn++]={j,-scale};diagonal+=1.;}};
        add(x>0,i-1);add(x+1<g.nx,i+1);add(y>0,i-g.nx);add(y+1<g.ny,i+g.nx);
        add(z>0,i-g.nx*g.ny);add(z+1<g.nz,i+g.nx*g.ny);
        row[nn++]={i,diagonal*scale};std::sort(row,row+nn);
        for(int k=0;k<nn;++k){A.ci[A.rp[i]+k]=row[k].first;A.val[A.rp[i]+k]=row[k].second;}
    }
    return A;
}
} // namespace smoke
