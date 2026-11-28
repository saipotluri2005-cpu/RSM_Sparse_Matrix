#pragma once
namespace smoke {
__device__ float3 plus(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 times(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
__device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 unit(float3 a){return times(a,rsqrtf(fmaxf(dot3(a,a),1e-20f)));}
__device__ float3 cross3(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__global__ void raymarch(Grid g,const float* rho,unsigned char* rgb,int width,int height,float azimuth,float elevation) {
    for(int index=blockIdx.x*blockDim.x+threadIdx.x;index<width*height;index+=blockDim.x*gridDim.x){
        int x=index%width,y=index/width;
        float az=azimuth*.01745329252f,el=elevation*.01745329252f;
        float3 target=make_float3(.5f,.77f,.5f);
        float3 origin=plus(target,make_float3(3.f*sinf(az)*cosf(el),3.f*sinf(el),3.f*cosf(az)*cosf(el)));
        float3 forward=unit(plus(target,times(origin,-1))),right=unit(cross3(forward,make_float3(0,1,0))),up=cross3(right,forward);
        float px=(2.f*(x+.5f)/width-1.f)*float(width)/height*.38f,py=(1.f-2.f*(y+.5f)/height)*.38f;
        float3 direction=unit(plus(forward,plus(times(right,px),times(up,py))));
        float near_t=0,far_t=10;
        float oo[3]={origin.x,origin.y,origin.z},dd[3]={direction.x,direction.y,direction.z},bounds[3]={1.f,g.ly,1.f};
        for(int c=0;c<3;++c){float inv=1.f/(fabsf(dd[c])<1e-8f?copysignf(1e-8f,dd[c]):dd[c]);
            float a=-oo[c]*inv,b=(bounds[c]-oo[c])*inv;near_t=fmaxf(near_t,fminf(a,b));far_t=fminf(far_t,fmaxf(a,b));}
        float3 background=make_float3(.035f+.025f*(1.f-float(y)/height),.055f,.085f);
        if(direction.y<-.00001f){
            float t=-origin.y/direction.y;float3 p=plus(origin,times(direction,t));
            if(t>0&&p.x>-.35f&&p.x<1.35f&&p.z>-.35f&&p.z<1.35f){
                float edge=fminf(fabsf(p.x*10.f-roundf(p.x*10.f)),fabsf(p.z*10.f-roundf(p.z*10.f)));
                background=edge<.02f?make_float3(.14f,.18f,.23f):make_float3(.08f,.11f,.15f);
                if((p.x-.5f)*(p.x-.5f)+(p.z-.5f)*(p.z-.5f)<.006f)background=make_float3(.65f,.25f,.08f);
            }
        }
        float3 color=make_float3(0,0,0);float transmission=1;
        float ds=g.h*.7f;
        for(float t=near_t+.5f*ds;t<far_t&&transmission>.015f;t+=ds){
            float3 p=plus(origin,times(direction,t));float density=sample(rho,g,p);
            if(density<.0001f)continue;
            float alpha=1.f-expf(-density*16.f*ds);
            float3 light=unit(make_float3(-.6f,.9f,.5f));
            float shadow=0;
            for(int k=1;k<=4;++k){float3 q=plus(p,times(light,.035f*k));
                if(q.x>0&&q.x<1&&q.y>0&&q.y<g.ly&&q.z>0&&q.z<1)shadow+=sample(rho,g,q)*.035f;}
            float shade=.3f+.7f*expf(-12.f*shadow);
            float warm=expf(-8.f*p.y);
            float3 tint=make_float3(.80f+.18f*warm,.87f-.13f*warm,.94f-.40f*warm);
            color=plus(color,times(tint,transmission*alpha*shade));transmission*=1-alpha;
        }
        color=plus(color,times(background,transmission));
        rgb[3*index]=static_cast<unsigned char>(255.f*powf(fminf(color.x,1.f),.8f));
        rgb[3*index+1]=static_cast<unsigned char>(255.f*powf(fminf(color.y,1.f),.8f));
        rgb[3*index+2]=static_cast<unsigned char>(255.f*powf(fminf(color.z,1.f),.8f));
    }
}
__global__ void compact_density(Grid original,const float* rho,Grid compact,float* output){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<compact.n;i+=blockDim.x*gridDim.x){
        float3 p=make_float3((i%compact.nx+.5f)*compact.h,((i/compact.nx)%compact.ny+.5f)*compact.h,
                             (i/(compact.nx*compact.ny)+.5f)*compact.h);
        output[i]=sample(rho,original,p);
    }
}
} // namespace smoke
