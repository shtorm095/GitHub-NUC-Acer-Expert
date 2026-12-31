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
struct Layer {Request r; Mat w[3];};
struct Batch {std::vector<Byte>x; std::vector<Route>jobs; std::vector<float>out,parts; std::array<Byte,512> tile{};u32 n=0;};
inline int threads(){
    auto t=getenv("EX9_THREADS");
    return std::max(1,std::min(32,t?atoi(t):int(std::thread::hardware_concurrency())));
}
}
#include "gpu.hpp"
#include "tiles.hpp"
namespace ex5 {
// Assign an entire token to a thread so only one thread writes each weighted sum.
inline void eval(const Layer &l,Batch &b) {
    const u32 d=l.r.dim,h=l.r.ff;
    b.parts.clear();
    b.out.assign(b.n*d,0.f);
    if(b.jobs.empty())return;
    auto projected=project(l,b);
    if(!projected){eval_tiles(l,b);return;}
    Batch down;
    if(projected){
        down.n=u32(b.jobs.size());down.jobs=b.jobs;
        down.x.resize(qsize(h)*down.n);
        for(u32 k=0;k<down.n;k++)down.jobs[k].token=k;
    }
    std::vector<size_t> first(b.n+1);
    for(auto &j:b.jobs) first[j.token+1]++;
    for(u32 t=0;t<b.n;t++) first[t+1]+=first[t];
    std::atomic<u32> next{0};
    auto task=[&]{
        alignas(64) float z[2048],gate[2048],up[2048];
        alignas(64) Byte q[8*292]{};
        for(u32 t;(t=next++)<b.n;){
            auto x=b.x.data()+t*qsize(d);
            for(size_t k=first[t];k<first[t+1];k++){
                auto j=b.jobs[k];
                for(u32 i=0;i<h;i++){
                    gate[i]=projected?projected[k*h+i]:l.w[0].dot(d,j.expert,i,x);
                    up[i]=(projected?projected[(b.jobs.size()+k)*h+i]:l.w[1].dot(d,j.expert,i,x));
                }
                ggml_vec_swiglu_f32(h,z,gate,up);
                quantize_row_q8_K_ref(z,q,h);
                if(projected){memcpy(down.x.data()+k*qsize(h),q,qsize(h));continue;}
                for(u32 i=0;i<d;i++) b.out[t*d+i]+=j.score*l.w[2].dot(h,j.expert,i,q);
            }
        }
    };
    auto parallel=[&](auto &fn){
    std::vector<std::thread> pool;
    int nt=std::min<int>(b.n,threads());
    pool.reserve(nt);
    try{for(int i=1;i<nt;i++)pool.emplace_back(fn);}catch(const std::system_error&){}
    fn();
    for(auto &p:pool)p.join();
    };
    parallel(task);
    if(projected){
        Layer dl=l;std::swap(dl.r.dim,dl.r.ff);dl.r.bits[0]=l.r.bits[2];dl.w[0]=l.w[2];
        auto y=project(dl,down,true);
        next=0;
        auto reduce=[&]{
            for(u32 t;(t=next++)<b.n;){
                for(size_t k=first[t];k<first[t+1];k++){
                    auto j=b.jobs[k];auto q=down.x.data()+k*qsize(h);
                    for(u32 i=0;i<d;i++)b.out[t*d+i]+=j.score*(y?y[k*d+i]:l.w[2].dot(h,j.expert,i,q));
                }
            }
        };
        parallel(reduce);
    }
}
}
