#include <cstring>
#include <future>
#include "ggml-backend.h"
extern "C" uint64_t duo_weight_epoch(void);
extern "C" bool duo_weight_acquire(uint64_t);
extern "C" void duo_weight_release(void);
#include "expert.hpp"
#include "ggml-cpu.h"
#include "plan.hpp"
#include "wire.hpp"
#include <vector>
#include <random>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
static void check(bool b){if(!b)throw std::runtime_error("test failed");}
static void run(int n,bool fused,int il,int d=256,int h=256){
    ggml_context *c=ggml_init({size_t(256)<<20,nullptr,false});
    std::mt19937 rng(3643);
    std::uniform_real_distribution<float> random(-0.15f,0.15f);
    constexpr int E=12;
    auto matrix=[&](int a,int b,ggml_type type){
        auto m=ggml_new_tensor_3d(c,type,a,b,E);
        std::vector<float> z(a*b*E);
        for(auto &f:z)f=random(rng);
        check(ggml_quantize_chunk(type,z.data(),m->data,0,b*E,a,nullptr)==ggml_nbytes(m));return m;
    };
    auto g=matrix(d,h,GGML_TYPE_Q4_K),u=matrix(d,h,fused?GGML_TYPE_Q4_K:GGML_TYPE_Q5_K),v=matrix(h,d,GGML_TYPE_Q6_K);
    ggml_tensor *gu=nullptr;
    if(fused){
        gu=ggml_new_tensor_3d(c,g->type,d,h*2,E);
        for(int i=0;i<E;i++)for(auto m:{g,u})
            memcpy((char*)gu->data+i*gu->nb[2]+(m==u)*m->nb[2],(char*)m->data+i*m->nb[2],m->nb[2]);
    }
    auto x=ggml_new_tensor_2d(c,GGML_TYPE_F32,d,n);
    auto raw=ggml_new_tensor_2d(c,GGML_TYPE_I32,E,n);
    auto ids=ggml_view_2d(c,raw,8,n,raw->nb[1],0);
    auto scores=ggml_new_tensor_3d(c,GGML_TYPE_F32,1,8,n);
    for(int i=0;i<n*d;i++)((float*)x->data)[i]=random(rng);
    for(int i=0;i<n;i++)for(int k=0;k<8;k++){
        ((int*)raw->data)[i*E+k]=(k+3*i)%E;
        ((float*)scores->data)[8*i+k]=(k+1)/36.f;
    }
    auto result=ex5::build(c,x,ids,scores,fused?nullptr:g,fused?nullptr:u,v,gu,il,il%2);
    if(n<32){check(!result);puts("local decode selector OK");ggml_free(c);return;}
    check(result!=nullptr);
    auto xx=ggml_reshape_3d(c,x,d,1,n);
    auto mid=ggml_swiglu_split(c,ggml_mul_mat_id(c,g,xx,ids),ggml_mul_mat_id(c,u,xx,ids));
    auto weighted=ggml_mul(c,ggml_mul_mat_id(c,v,mid,ids),scores);
    auto graph=ggml_new_graph(c);
    ggml_build_forward_expand(graph,weighted);ggml_build_forward_expand(graph,result);
    check(ggml_graph_compute_with_ctx(c,graph,3)==GGML_STATUS_SUCCESS);
    float err=0,maxv=0;
    for(int i=0;i<n;i++)for(int j=0;j<d;j++){
        float ref=0;
        for(int k=0;k<8;k++)ref+=((float*)weighted->data)[(i*8+k)*d+j];
        float got=((float*)result->data)[i*d+j];check(std::isfinite(got)&&std::isfinite(ref));
        err=std::max(err,std::abs(ref-got));maxv=std::max(maxv,std::abs(ref));
    }
    printf("tokens=%d d=%d h=%d fused=%d max_abs=%g reference_peak=%g\n",n,d,h,int(fused),err,maxv);
    check(maxv>0.001f&&err<0.0001f);
    ggml_free(c);
}
int main(){
    ex5::Deadline timer; check(timer.millis()==30000);
    timer.observe(1000); check(timer.millis()==1500);
    timer.failed(); check(timer.millis()==3000);
    timer.observe(3000000); check(timer.millis()>3000);
    for(int i=0;i<10;i++)timer.failed();
    check(timer.millis()==60000);
    fprintf(stderr,"EX9 adaptive deadline passed\n");
    auto buffer=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),4096);
    check(buffer!=nullptr);
    ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto epoch=duo_weight_epoch();
    check(duo_weight_acquire(epoch));
    std::promise<void> started;
    auto unload=std::async(std::launch::async,[&]{started.set_value();ggml_backend_buffer_free(buffer);});
    started.get_future().wait();
    auto waiting=unload.wait_for(std::chrono::milliseconds(15));
    duo_weight_release();
    unload.get();
    check(waiting==std::future_status::timeout && !duo_weight_acquire(epoch));
    fprintf(stderr,"EX9 unload guard passed\n");
    ggml_cpu_init();
    unsigned hist[9]={};hist[8]=64;
    ex5::Plan q;check(!q.limit(hist,512,64));
    q={20,512,1,0,0};check(q.limit(hist,512,64)==4);
    q.attention=256;check(q.limit(hist,512,64,true)==6);
    q.fixed=600;check(!q.limit(hist,512,64));
    run(1,false,0);run(31,false,0);run(32,false,1);run(64,false,2);run(128,true,3);
    run(259,false,4);run(256,true,5);run(128,false,6,2048,512);
    puts("EX9 graph tests passed");
}
