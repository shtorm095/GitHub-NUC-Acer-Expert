#include "math.hpp"
#include <map>
using namespace ex5;
struct Stored {Layer l;std::vector<Byte> data[3];};
static void session(Socket &s){
    std::map<u32,Stored> models;
    size_t used=0;
    u32 last=0;
    for(;;){
        Request r;
        s.limit(600000); s.options(600000); s.readall(&r,sizeof r);
        require(r.tag==magic && r.ver==version && r.seq==++last && r.layer<128);
        s.limit(60000); s.options(30000);
        Reply ans;ans.seq=r.seq;
        Batch b;
        if(r.op==LOAD){
            require(r.dim>=256&&r.dim<=4096&&r.ff>=256&&r.ff<=2048&&!(r.dim%256)&&!(r.ff%256)&&r.count>0&&r.count<=512);
            require(!models.count(r.layer));
            auto &m=models[r.layer];m.l.r=r;
            for(int i=0;i<3;i++){
                size_t len=span(r,i)*r.count;
                require(len && (used+=len)<=size_t(12)<<30);
                m.data[i].resize(len); s.readall(m.data[i].data(),len);
                m.l.w[i]={m.data[i].data(),span(r,i),r.bits[i]};
            }
            ans.items=r.count;
            fprintf(stderr,"EX9 layer=%u weights_MiB=%zu\n",r.layer,used>>20);
        }else if(r.op==RUN){
            auto &m=models.at(r.layer).l;
            require(r.tokens>0&&r.tokens<=max_batch&&r.tasks>0&&r.tasks<=r.tokens*8);
            b.n=r.tokens;b.x.resize(qsize(m.r.dim)*b.n);b.jobs.resize(r.tasks);
            s.readall(b.jobs.data(),r.tasks*sizeof(Route));s.readall(b.tile.data(),b.tile.size());s.readall(b.x.data(),b.x.size());
            u32 t=0;
            for(auto &j:b.jobs){
                require(j.expert<m.r.count&&j.token>=t&&j.token<b.n&&std::isfinite(j.score));t=j.token;
            }
            auto a=us();eval(m,b);ans.work=u32(us()-a);ans.items=u32(b.out.size());
        }else require(r.op==ECHO);
        s.sendall(&ans,sizeof ans);if(!b.out.empty())s.sendall(b.out.data(),b.out.size()*4);
    }
}
int main(int argc,char **argv){
#ifdef _WIN32
    WSADATA w;if(WSAStartup(MAKEWORD(2,2),&w))return 2;
#endif
    try{
        std::string mode=argc==2?argv[1]:"usb4";
        auto addr=endpoint(mode,true), allowed=endpoint(mode,false);
        Socket server;server.h=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);require(server.h!=bad);
#ifndef _WIN32
        int one=1;setsockopt(server.h,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one);
#endif
        require(bind(server.h,(sockaddr*)&addr,sizeof addr)==0&&listen(server.h,1)==0);
        fprintf(stderr,"Acer Expert 0.9.1 | %s | TCP 50778 | %d CPU threads\n",mode.c_str(),threads());
        for(;;){
            Socket s;sockaddr_in peer{};
#ifdef _WIN32
            int len=sizeof peer;
#else
            socklen_t len=sizeof peer;
#endif
            s.h=accept(server.h,(sockaddr*)&peer,&len);
            require(s.h!=bad);
            if(peer.sin_addr.s_addr!=allowed.sin_addr.s_addr)continue;
            try{s.options(5000);session(s);}catch(const std::exception& e){fprintf(stderr,"session closed: %s\n",e.what());}
        }
    }catch(...){fprintf(stderr,"Check direct IP, link name and port 50778.\n");return 1;}
}
