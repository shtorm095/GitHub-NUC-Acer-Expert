#include "resident.hpp"
#include <map>
#include <atomic>
#include <mutex>
#include <thread>
#include <memory>
using namespace ex5;
// Shared, immutable once published. Old sessions pin their own generation.
static std::atomic<size_t> allocated{0};
static std::mutex registry, execution;
struct Stored {
    std::mutex transfer;
    size_t reserved=0;
    ~Stored(){allocated-=reserved;}
    Layer l;
    Identity key{};
    size_t received=0;
    bool complete=false;
    HostBytes data[3];
    void fill(Socket &s,bool check){
        size_t start=0;
        for(int i=0;i<3;i++){
            size_t stride=span(l.r,i),n=stride*l.r.count;
            if(received<start+n){
                data[i].resize(n);
                const auto prefix=received-start;
                s.readall(data[i].data()+prefix,n-prefix,&received);
                if(check){
                    received=start;
                    require(digest(data[i].data(),n)==key[i]);
                    received=start+n;
                }
            }
            l.host[i]=data[i];
            l.w[i]={data[i].data(),stride,l.r.bits[i]};
            start+=n;
        }
        complete=true;
    }
};
using Bank=std::shared_ptr<Stored>;
using Banks=std::map<u32,Bank>;
static void session(Socket &s,Banks &cache){
    std::array<Bank,128> bound{};
    bool resume=false;
    u32 last=0;
    for(;;){
        Request r;
        s.limit(600000); s.options(600000); s.readall(&r,sizeof r);
        require(r.tag==magic && r.ver==version && r.seq==++last && r.layer<128);
        s.limit(60000); s.options(30000);
        Reply ans;ans.seq=r.seq;
        Batch b;
        if(r.op==ECHO){
            require(last==1);
            resume=r.tasks==resume_v1 && can_resume();
            if(resume)ans.work=resume_v1;
        }else if(r.op==LOAD || r.op==RESUME){
            const bool keep=r.op==RESUME;
            require(!bound[r.layer] && (!keep || resume));
            const size_t n=bank_size(r);
            Identity key{};
            if(keep)s.readall(key.data(),sizeof key);
            Bank bank;
            {
                std::lock_guard<std::mutex> hold(registry);
                if(keep){
                    auto it=cache.find(r.layer);
                    if(it!=cache.end()){
                        if(same_layout(it->second->l.r,r)&&it->second->key==key)bank=it->second;
                        else cache.erase(it);
                    }
                }
                if(!bank){
                    require(allocated.load()+n<=(size_t(12)<<30));
                    static uint64_t serial=0;
                    bank=std::make_shared<Stored>();
                    allocated+=n;bank->reserved=n;
                    bank->l.generation=++serial;bank->l.r=r;bank->key=key;
                    if(keep)cache[r.layer]=bank;
                }
            }
            auto &m=*bank;
            std::lock_guard<std::mutex> upload(m.transfer);
            size_t offset=m.received;
            if(keep){
                Reply progress;progress.seq=r.seq;progress.work=u32(offset);
                s.sendall(&progress,sizeof progress);
            }
            if(!m.complete)m.fill(s,keep);
            require(m.complete && m.received==n);
            bound[r.layer]=bank;
            ans.items=r.count;
            fprintf(stderr,"EX9 layer=%u weights_MiB=%zu reused_bytes=%zu received_bytes=%zu\n",r.layer,allocated.load()>>20,offset,n-offset);
        }else if(r.op==RUN){
            require(bool(bound[r.layer]));
            const auto &m=bound[r.layer]->l;
            require(r.dim==m.r.dim && r.ff==m.r.ff && r.count>=m.r.count && std::equal(r.bits,r.bits+3,m.r.bits));
            require(r.tokens>0&&r.tokens<=max_batch&&r.tasks>0&&r.tasks<=r.tokens*8);
            b.n=r.tokens;b.x.fresh(qsize(m.r.dim)*b.n);b.jobs.resize(r.tasks);
            s.readall(b.jobs.data(),r.tasks*sizeof(Route));s.readall(b.tile.data(),b.tile.size());s.readall(b.x.data(),b.x.size());
            u32 t=0;
            for(auto &j:b.jobs){
                require(j.expert<m.r.count&&j.token>=t&&j.token<b.n&&std::isfinite(j.score));t=j.token;
            }
            std::lock_guard<std::mutex> gpu(execution);
            auto a=us();eval(m,b);ans.work=u32(us()-a);ans.items=u32(b.out.size());
        }else require(false);
        s.sendall(&ans,sizeof ans);if(!b.out.empty())s.sendall(b.out.data(),b.out.size()*4);
    }
}
int main(int argc,char **argv){
#ifdef _WIN32
    WSADATA w;if(WSAStartup(MAKEWORD(2,2),&w))return 2;
#endif
    try{
        std::string mode=argc>=2?argv[1]:"usb4";
#ifdef _WIN32
        if(argc==3){
            std::string gpu=argv[2];
            require(gpu=="auto"||gpu=="off"||gpu=="on");
            require(_putenv_s("EX9_GPU",argv[2])==0);
        }
#endif
        auto addr=endpoint(mode,true), allowed=endpoint(mode,false);
        Socket server;server.h=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);require(server.h!=bad);
#ifndef _WIN32
        int one=1;setsockopt(server.h,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one);
#endif
        require(bind(server.h,(sockaddr*)&addr,sizeof addr)==0&&listen(server.h,8)==0);
        fprintf(stderr,"Acer Expert 0.9.7 | %s | TCP 50778 | %d CPU threads\n",mode.c_str(),threads());
        static auto &cache=*new Banks;
        static std::atomic<unsigned> clients{0};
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
            if(clients.load()>=8)continue;
            auto connection=std::make_shared<Socket>();
            std::swap(connection->h,s.h);
            ++clients;
            try{
                std::thread([connection]{
                    try{connection->options(5000);session(*connection,cache);}
                    catch(const std::exception& e){fprintf(stderr,"session closed: %s\n",e.what());}
                    --clients;
                }).detach();
            }catch(...){--clients;}

        }
    }catch(...){fprintf(stderr,"Check direct IP, link name and port 50778.\n");return 1;}
}
