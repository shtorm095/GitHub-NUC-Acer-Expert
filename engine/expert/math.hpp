#pragma once
#include <array>
#include "wire.hpp"
#include <thread>
#include <system_error>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
extern "C" {
#define DOT5(name) void name(int,float*,size_t,const void*,size_t,const void*,size_t,int)
DOT5(ggml_vec_dot_q4_K_q8_K);
DOT5(ggml_vec_dot_q5_K_q8_K);
DOT5(ggml_vec_dot_q6_K_q8_K);
#undef DOT5
void ggml_vec_swiglu_f32(int,float*,const float*,const float*);
void quantize_row_q8_K_ref(const float*,void*,int64_t);
}
namespace ex5 {
struct Mat {
    const Byte *data{};
    size_t stride=0;
    u32 bits=0;
    float dot(int n,u32 e,u32 row,const Byte *q)const{
        auto f=bits==4?ggml_vec_dot_q4_K_q8_K:bits==5?ggml_vec_dot_q5_K_q8_K:ggml_vec_dot_q6_K_q8_K;
        float y;
        f(n,&y,0,data+stride*e+row*bytes(bits)*(n/256),0,q,0,1);
        return y;
    }
};
struct Layer {Request r; Mat w[3]; uint64_t generation=0;};
struct Batch {std::vector<Byte>x; std::vector<Route>jobs; std::vector<float>out,parts; std::array<Byte,512> tile{};u32 n=0;};
inline int threads(){
    auto t=getenv("EX9_THREADS");
    return std::max(1,std::min(32,t?atoi(t):int(std::thread::hardware_concurrency())));
}
}
#include "gpu.hpp"
#include "tiles.hpp"
namespace ex5 {
inline void eval(const Layer &l,Batch &b){
    const u32 d=l.r.dim;
    b.parts.clear();b.out.assign(b.n*d,0.f);
    if(b.jobs.empty())return;
    if(cpu_only(l)){eval_tiles(l,b);return;}
    static std::unique_ptr<Vulkan> gpu;
    auto &state=decisions().at(l.r.layer);
    if(state.generation!=l.generation || !l.generation)state={l.generation,0};
    try{
        if(!gpu){gpu.reset(new Vulkan);gpu->init();}
        const auto start=us();
        auto y=gpu->run(l,b);
        if(y){
            size_t total=b.jobs.size()*d;
            std::vector<float> parts(total);
            for(size_t i=0;i<total;i++){
                parts[i]=y[i]*b.jobs[i/d].score;
                require(std::isfinite(parts[i]));
            }
            auto elapsed=us()-start;
            if(!state.selected){
                // Verify every routed contribution, using the existing parallel CPU implementation.
                auto a=us();eval_tiles(l,b);auto cpu=us()-a;
                float worst=0;
                for(size_t i=0;i<total;i++){
                    require(std::isfinite(b.parts[i]));
                    worst=std::max(worst,std::abs(parts[i]-b.parts[i])/(1+std::abs(b.parts[i])));
                }
                std::vector<float> sum(b.out.size(),0);
                for(size_t k=0;k<b.jobs.size();k++)
                    for(u32 j=0;j<d;j++)sum[b.jobs[k].token*d+j]+=parts[k*d+j];
                for(size_t i=0;i<sum.size();i++){
                    require(std::isfinite(sum[i])&&std::isfinite(b.out[i]));
                    worst=std::max(worst,std::abs(sum[i]-b.out[i])/(1+std::abs(b.out[i])));
                }
                state.selected=worst<=0.0001f && (strcmp(getenv("EX9_GPU"),"auto")||elapsed<cpu)?1:-1;
                fprintf(stderr,"EX9 Vulkan layer=%u fused_error=%g gpu_us=%lld cpu_parallel_us=%lld checked=%zu selected=%d\n",
                    l.r.layer,worst,(long long)elapsed,(long long)cpu,total,state.selected==1);
                if(state.selected<0)return;
                std::fill(b.out.begin(),b.out.end(),0.f);
            }
            b.parts.swap(parts);
            reduce_parts(b,b.out.data(),d);
            return;
        }
    }catch(...){
        gpu.reset();gpu_disabled()=true;
        fprintf(stderr,"EX9 Vulkan unavailable, using CPU\n");
    }
    b.out.assign(b.n*d,0.f);eval_tiles(l,b);
}
}
