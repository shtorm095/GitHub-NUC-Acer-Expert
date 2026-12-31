#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <unistd.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif
#include <algorithm>
#include <cerrno>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <limits>
#include <cstdint>
namespace ex5 {
#ifdef _WIN32
using handle=SOCKET;
constexpr handle bad=INVALID_SOCKET;
inline void close_fd(handle h){closesocket(h);}
#else
using handle=int;
constexpr handle bad=-1;
inline void close_fd(handle h){::close(h);}
#endif
using u32=uint32_t;
using clock=std::chrono::steady_clock;
constexpr u32 magic=0x39505845u, version=9, max_batch=128;
inline void require(bool b){if(!b)throw std::runtime_error("protocol or connection error");}
inline sockaddr_in local(unsigned port) {
    require(port>1023 && port<=65535);
    sockaddr_in a{}; a.sin_family=AF_INET;a.sin_port=htons((unsigned short)port);
    a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);return a;
}
struct Socket {
    handle h=bad;
    clock::time_point deadline{};
    Socket()=default;
    Socket(const Socket&)=delete;
    ~Socket(){reset();}
    void reset(){if(h!=bad)close_fd(h);h=bad;}
    void options(int millis){
        int one=1;
        require(setsockopt(h,IPPROTO_TCP,TCP_NODELAY,(const char*)&one,sizeof one)==0);
#ifdef _WIN32
        DWORD t=(DWORD)millis;
#else
        timeval t{millis/1000,(millis%1000)*1000};
#endif
        for(int opt:{SO_SNDTIMEO,SO_RCVTIMEO})require(setsockopt(h,SOL_SOCKET,opt,(const char*)&t,sizeof t)==0);
    }
    void limit(int ms){deadline=clock::now()+std::chrono::milliseconds(ms);}
    void sendall(const void *p,size_t n){
        const char *b=(const char*)p;
        while(n){
            require(clock::now()<deadline);int len=int(std::min<size_t>(n,1048576));
#ifdef _WIN32
            auto r=send(h,b,len,0);
#else
            auto r=send(h,b,len,MSG_NOSIGNAL);
            if(r<0 && errno==EINTR)continue;
#endif
            require(r>0);b+=r;n-=r;
        }
    }
    void readall(void *p,size_t n,size_t *received=nullptr){
        char *b=(char*)p;
        while(n){
            require(clock::now()<deadline);int len=int(std::min<size_t>(n,1048576));
            auto r=recv(h,b,len,0);
#ifndef _WIN32
            if(r<0 && errno==EINTR)continue;
#endif
            require(r>0);b+=r;n-=r;if(received)*received+=size_t(r);
        }
    }
};
using Byte=unsigned char;
inline int64_t us(){return std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count();}
enum { LOAD=1, RUN=2, ECHO=3, RESUME=4 };
constexpr u32 resume_v1=0x31534d52u;
struct Request { u32 tag=magic, ver=version, seq=0, op=0, layer=0, dim=0, ff=0, count=0, bits[3]{}, tokens=0, tasks=0; };
struct Route {u32 token,expert; float score;};
struct Reply {u32 tag=magic,seq=0,work=0,items=0;};
static_assert(sizeof(Request)==52 && sizeof(Route)==12 && sizeof(Reply)==16);
inline size_t bytes(u32 b){return b==4?144:b==5?176:b==6?210:0;}
inline size_t qsize(u32 d){return d/256*292;}
inline size_t span(const Request &r,int m){return r.dim/256*r.ff*bytes(r.bits[m]);}
inline sockaddr_in endpoint(std::string mode,bool acer) {
    auto a=local(50778);
    if(mode=="loop")return a;
    require(mode=="usb4"||mode=="lan");
    a.sin_addr.s_addr=htonl(0x0a4d0000u | (mode=="usb4"?78u:77u)<<8 | (acer?2:1));
    return a;
}
}
