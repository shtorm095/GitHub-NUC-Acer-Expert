#pragma once
#include "wire.hpp"
#include <array>
#include <memory>
#include <mutex>
#include <future>
#include <fstream>
#include <filesystem>
#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <fcntl.h>
#else
#include <windows.h>
#endif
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
// Shared immutable backing while a Vulkan submission can still read it.
struct HostBytes {
    std::shared_ptr<Byte> ptr;
    size_t len=0,allocated=0;
    Byte* data() const {return ptr.get();}
    size_t size() const {return len;}
    void fresh(size_t n){
        if(len==n && ptr.use_count()==1)return;
        constexpr size_t align=65536;
        require(n && n<=size_t(1)<<32);
        size_t rounded=(n+align-1)&~(align-1);
        std::shared_ptr<Byte> base(new Byte[rounded+align-1],std::default_delete<Byte[]>());
        ptr=std::shared_ptr<Byte>(base,reinterpret_cast<Byte*>((uintptr_t(base.get())+align-1)&~(align-1)));
        len=n;allocated=rounded;
    }
    void resize(size_t n){if(n!=len)fresh(n);}
    void assign(size_t n,Byte c){fresh(n);memset(data(),c,n);}
};
struct Lease {
    std::mutex lock;
    bool cancelled=false;
};
struct Layer {Request r; Mat w[3]; uint64_t generation=0; HostBytes host[3]; std::shared_ptr<Lease> lease;};
struct Batch {HostBytes x; std::vector<Route>jobs; std::vector<float>out,parts; std::array<Byte,512> tile{};u32 n=0;};
inline int threads(){
    auto t=getenv("EX9_THREADS");
    return std::max(1,std::min(32,t?atoi(t):int(std::thread::hardware_concurrency())));
}
}
#include "gpu.hpp"
#include "tiles.hpp"
#include "state.hpp"
#include "watch.hpp"
namespace ex5 {
inline void eval(const Layer &l,Batch &b){
    const u32 d=l.r.dim;
    b.parts.clear();b.out.assign(b.n*d,0.f);
    if(b.jobs.empty())return;
    reenable();
    auto &state=decisions().at(l.r.layer);
    if(state.generation!=l.generation||!l.generation){
        state={l.generation,0};
        if(getenv("EX9_GPU")&&!strcmp(getenv("EX9_GPU"),"auto")){
            state.prior=hint(profile(l.r));
            if(state.prior==-1)state.selected=-1;
            if(state.prior)fprintf(stderr,"EX9 warm_hint layer=%u prior=%d\n",l.r.layer,state.prior);
        }
    }
    if(cpu_only(l)){eval_tiles(l,b);return;}
    try{
        const auto start=us();
        bool automatic=!strcmp(getenv("EX9_GPU"),"auto");
        int mode=state.selected>0?state.selected:(automatic?state.next():(getenv("EX9_VK_SPLIT")?2:1));
        auto result=submit_gpu(l,b,mode==2,!state.selected);
        if(!result.sum.empty()){
            size_t total=b.jobs.size()*d;
            auto &parts=result.parts;
            for(float value:parts)require(std::isfinite(value));
            for(float value:result.sum)require(std::isfinite(value));
            auto elapsed=us()-start;
            if(!state.selected){
                // Verify every routed contribution, using the existing parallel CPU implementation.
                auto a=us();eval_tiles(l,b);auto cpu=us()-a;
                float worst=0;
                for(size_t i=0;i<total;i++){
                    require(std::isfinite(b.parts[i]));
                    worst=std::max(worst,std::abs(parts[i]-b.parts[i])/(1+std::abs(b.parts[i])));
                }
                auto &sum=result.sum;
                for(size_t i=0;i<sum.size();i++){
                    require(std::isfinite(sum[i])&&std::isfinite(b.out[i]));
                    worst=std::max(worst,std::abs(sum[i]-b.out[i])/(1+std::abs(b.out[i])));
                }
                if(automatic && state.prior==mode && worst<=0.0001f && elapsed<cpu){
                    state.selected=mode;
                }else if(automatic)state.observe(mode,worst<=0.0001f,double(elapsed)/std::max<double>(1,cpu));
                else state.selected=worst<=0.0001f?mode:-1;
                fprintf(stderr,"EX9 Vulkan layer=%u %s_error=%g gpu_us=%lld cpu_parallel_us=%lld checked=%zu selected=%d samples=%d,%d\n",
                    l.r.layer,mode==1?"fused":"split",worst,(long long)elapsed,(long long)cpu,total,state.selected,state.count[0],state.count[1]);
                if(state.selected){
                    if(automatic)remember(profile(l.r),state.selected);
                }
                if(automatic || state.selected<0)return;
                std::fill(b.out.begin(),b.out.end(),0.f);
            }
            b.out.swap(result.sum);
            b.parts.clear();
            return;
        }
    }catch(...){
        gpu_disabled()=true;retry_at()=us()+1000LL*interval("EX9_RETRY_MS",30000);
        fprintf(stderr,"EX9 Vulkan unavailable, using CPU\n");
    }
    b.out.assign(b.n*d,0.f);eval_tiles(l,b);
}
}
