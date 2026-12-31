#include "resident.hpp"
#include <map>
using namespace ex5;
struct Stored {
    Layer l;
    Identity key{};
    size_t received=0;
    bool complete=false;
    HostBytes data[3];
    std::string name()const{return "bank-"+std::to_string(l.r.layer)+".bin";}
    void restore(){
        try{
            auto dir=directory();if(dir.empty()||getenv("EX9_NO_DISK"))return;
            auto path=dir/name();
            if(!fs::is_regular_file(path)||fs::is_symlink(path)||fs::file_size(path)!=sizeof(key)+bank_size(l.r))return;
            std::ifstream in(path,std::ios::binary);
            Identity id{};
            if(!in.read((char*)id.data(),sizeof id)||id!=key)return;
            for(int i=0;i<3;i++){
                size_t stride=span(l.r,i),n=stride*l.r.count;
                data[i].resize(n);
                if(!in.read((char*)data[i].data(),n)||digest(data[i].data(),n)!=key[i])return;
                l.host[i]=data[i];l.w[i]={data[i].data(),stride,l.r.bits[i]};
            }
            received=bank_size(l.r);complete=true;
            fprintf(stderr,"EX9 disk_hit layer=%u bytes=%zu\n",l.r.layer,received);
        }catch(...){}
    }
    void persist(){
        if(getenv("EX9_NO_DISK")||directory().empty())return;
        if(!save(name(),[&](std::ostream &o){
            o.write((const char*)key.data(),sizeof key);
            for(auto &d:data)o.write((const char*)d.data(),d.size());
        }))fprintf(stderr,"EX9 disk_save_failed layer=%u\n",l.r.layer);
    }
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
using Banks=std::map<u32,Stored>;
static void session(Socket &s,Banks &cache){
    Banks legacy;
    std::array<const Layer*,128> bound{};
    size_t used=0;
    for(const auto &item:cache)used+=bank_size(item.second.l.r);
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
            auto &models=keep?cache:legacy;
            auto prev=models.find(r.layer);
            if(prev!=models.end() && (!same_layout(prev->second.l.r,r)||prev->second.key!=key)){
                used-=bank_size(prev->second.l.r);
                models.erase(prev);
            }
            if(!models.count(r.layer)){
                require(used+n<=(size_t(12)<<30));
                static uint64_t serial=0;
                auto &fresh=models[r.layer];fresh.l.generation=++serial;fresh.l.r=r;fresh.key=key;used+=n;
                if(keep)fresh.restore();
            }
            auto &m=models.at(r.layer);
            size_t offset=m.received;
            if(keep){
                Reply progress;progress.seq=r.seq;progress.work=u32(offset);
                s.sendall(&progress,sizeof progress);
            }
            if(!m.complete){m.fill(s,keep);if(keep)m.persist();}
            require(m.complete && m.received==n);
            bound[r.layer]=&m.l;
            ans.items=r.count;
            fprintf(stderr,"EX9 layer=%u weights_MiB=%zu reused_bytes=%zu received_bytes=%zu\n",r.layer,used>>20,offset,n-offset);
        }else if(r.op==RUN){
            require(bound[r.layer]);
            const auto &m=*bound[r.layer];
            require(r.dim==m.r.dim && r.ff==m.r.ff && r.count>=m.r.count && std::equal(r.bits,r.bits+3,m.r.bits));
            require(r.tokens>0&&r.tokens<=max_batch&&r.tasks>0&&r.tasks<=r.tokens*8);
            b.n=r.tokens;b.x.fresh(qsize(m.r.dim)*b.n);b.jobs.resize(r.tasks);
            s.readall(b.jobs.data(),r.tasks*sizeof(Route));s.readall(b.tile.data(),b.tile.size());s.readall(b.x.data(),b.x.size());
            u32 t=0;
            for(auto &j:b.jobs){
                require(j.expert<m.r.count&&j.token>=t&&j.token<b.n&&std::isfinite(j.score));t=j.token;
            }
            if(getenv("EX9_VK_TEST")&&getenv("EX9_TEST_PEER_MS"))std::this_thread::sleep_for(std::chrono::milliseconds(interval("EX9_TEST_PEER_MS",1)));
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
        std::string mode=argc==2?argv[1]:"usb4";
        auto addr=endpoint(mode,true), allowed=endpoint(mode,false);
        Socket server;server.h=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);require(server.h!=bad);
#ifndef _WIN32
        int one=1;setsockopt(server.h,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one);
#endif
        require(bind(server.h,(sockaddr*)&addr,sizeof addr)==0&&listen(server.h,1)==0);
        fprintf(stderr,"Acer Expert 0.9.6 | %s | TCP 50778 | %d CPU threads\n",mode.c_str(),threads());
        Banks cache;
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
            try{s.options(5000);session(s,cache);}catch(const std::exception& e){fprintf(stderr,"session closed: %s\n",e.what());}
        }
    }catch(...){fprintf(stderr,"Check direct IP, link name and port 50778.\n");return 1;}
}
