#pragma once
#include "math.hpp"
#ifdef _WIN32
#include <bcrypt.h>
#else
#include <dlfcn.h>
extern "C" {
#include "../vendor/hash/sha256/sha256.h"
}
#endif

namespace ex5 {
using Digest = std::array<Byte,32>;
using Identity = std::array<Digest,3>;
static_assert(sizeof(Identity)==96);
#ifndef _WIN32
using SHA256Fn=Byte*(*)(const Byte*,size_t,Byte*);
inline SHA256Fn hash_fn(){
    static auto fn=[]()->SHA256Fn {
        auto lib=dlopen("libcrypto.so.3",RTLD_NOW|RTLD_LOCAL);
        return lib?reinterpret_cast<SHA256Fn>(dlsym(lib,"SHA256")):nullptr;
    }();
    return fn;
}
#endif
inline bool can_resume(){return true;}
inline Digest digest(const Byte *p,size_t n){
    Digest out{};
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg=nullptr;
    require(n<=0xffffffffu && BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,NULL,0)>=0);
    BCRYPT_HASH_HANDLE hash=nullptr;
    auto status=BCryptCreateHash(alg,&hash,nullptr,0,nullptr,0,0);
    if(status>=0)status=BCryptHashData(hash,const_cast<Byte*>(p),ULONG(n),0);
    if(status>=0)status=BCryptFinishHash(hash,out.data(),ULONG(out.size()),0);
    if(hash)BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg,0);
    require(status>=0);
#else
    auto fn=hash_fn();
    if(fn)require(fn(p,n,out.data())==out.data());
    else sha256_hash(out.data(),p,n);
#endif
    return out;
}
inline size_t bank_size(const Request &r){
    require(r.dim>=256&&r.dim<=4096&&r.ff>=256&&r.ff<=2048&&!(r.dim%256)&&!(r.ff%256)&&r.count>0&&r.count<=512);
    size_t total=0;
    for(int i=0;i<3;i++){require(bytes(r.bits[i])>0);total+=span(r,i)*r.count;}
    require(total>0 && total<=size_t(256)<<20);
    return total;
}
inline bool same_layout(const Request &a,const Request &b){
    return a.layer==b.layer && a.dim==b.dim && a.ff==b.ff && a.count==b.count &&
        std::equal(a.bits,a.bits+3,b.bits);
}
}
