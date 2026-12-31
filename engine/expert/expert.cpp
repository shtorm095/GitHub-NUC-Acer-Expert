#include "expert.hpp"
#include "../src/llama-model.h"
#include <thread>
extern "C" bool duo_weight_acquire(uint64_t);
extern "C" void duo_weight_release(void);
#include "resident.hpp"
#include "plan.hpp"
#include "ggml-backend.h"
#include <mutex>
#include <future>
#include <condition_variable>
#include <array>
extern "C" uint64_t duo_weight_epoch(void);
namespace ex5 {
static std::string option(const char *key){auto p=getenv(key);return p?p:"";}
static bool active(){auto s=option("EX9_LINK");return s=="lan"||s=="usb4"||s=="loop";}
// Tune on actual prefill graphs. Ignore each cold bank load / calibration,
// then compare three warm samples per width, alternating for changing context.
struct Tuning { int width=64,count[2]{}; double values[2][3]{}; bool done=false;int64_t expires=0;int samples=0;bool loaded=false; };
static thread_local Tuning tuning_state;
static std::string chunk_key(){return "chunk-"+option("EX9_LINK")+"-"+option("EX9_GPU")+".txt";}
bool tuning(){
    if(!active()||option("EX9_CHUNK")!="auto")return false;
    auto &a=tuning_state;
    if(!a.loaded){
        a.loaded=true;
        auto saved=hint(chunk_key());
        if(saved==64||saved==128){
            a.width=saved;a.done=true;a.expires=us()+30000000LL;
            fprintf(stderr,"EX9 restored_chunk=%d\n",saved);
        }
    }
    if(a.done&&(us()>=a.expires||++a.samples>=interval("EX9_RETUNE",64))){
        int w=a.width;a=Tuning{};a.width=w;a.loaded=true;
        fprintf(stderr,"EX9 retune_chunk\n");
    }
    return !a.done;
}
int tile(){
    if(!active() || option("EX9_PIPE")=="off")return 0;
    auto mode=option("EX9_CHUNK");
    return mode=="auto"?tuning_state.width:mode=="64"?64:128;
}
void sample(int tokens,double elapsed){
    if(tokens<192 || tokens>256 || !tuning() || elapsed<=0)return;
    auto &a=tuning_state;
    int i=a.width==128;
    int n=a.count[i]++;
    if(n>0 && n<=3)a.values[i][n-1]=elapsed/tokens;
    fprintf(stderr,"EX9 tune width=%d tokens=%d sample=%d us_per_token=%.2f\n",a.width,tokens,n,elapsed/tokens);
    if(a.count[0]>=4 && a.count[1]>=4){
        for(auto &v:a.values)std::sort(v,v+3);
        a.width=a.values[0][1]<=a.values[1][1]?64:128;
        a.done=true;a.expires=us()+300000000LL;remember(chunk_key(),a.width);
        fprintf(stderr,"EX9 selected_chunk=%d median64=%.2f median128=%.2f\n",a.width,a.values[0][1],a.values[1][1]);
    }else a.width=i?64:128;
}
static thread_local Ahead *ahead=nullptr;
Ahead::Ahead(bool more,std::function<ggml_tensor*()> fn,bool cross):boundary(cross),previous(ahead),make(std::move(fn)){ahead=more?this:nullptr;}
Ahead::~Ahead(){ahead=previous;}
bool has_next(){return ahead!=nullptr;}
static thread_local int64_t stamp[128],attn_us[128];
static void mark(ggml_tensor*,const ggml_tensor*,int ith,int,void* arg){
    if(ith)return;
    auto id=uintptr_t(arg)&127;
    if(uintptr_t(arg)&128)attn_us[id]=us()-stamp[id];
    else {stamp[id]=us();attn_us[id]=0;}
}
ggml_tensor *start(ggml_context *c,ggml_tensor *x,int il){
    return active() && il>=0 && il<128 && x->ne[1]>=16 ?
        ggml_map_custom1_inplace(c,x,mark,1,(void*)uintptr_t(il)):x;
}
ggml_tensor *stop(ggml_context *c,ggml_tensor *x,int il){
    return ggml_map_custom1_inplace(c,x,mark,1,(void*)uintptr_t(il+128));
}
struct Record {
    const Byte *address=nullptr;
    unsigned cached=0;
    Plan p[129];
    bool ready[129]{};
    unsigned skipped[129]{};
};
struct Channel {
    Socket s; u32 seq=0; bool resume=false;
    int64_t retry=0;
    uint64_t epoch=0;
    Deadline timing[128][2];
    Record records[128]{};
    void drop(int seconds=30){
        s.reset();seq=0;resume=false;retry=us()+seconds*1000000LL;
        for(auto &r:records)r=Record{};
    }
    void begin(Request &r,u32 op){
        s.limit(op==RUN?timing[r.layer][r.tokens>64].millis():(op==LOAD||op==RESUME)?60000:10000);
        r.seq=++seq;r.op=op;s.sendall(&r,sizeof r);
    }
    u32 ack(size_t expected){
        Reply a;s.readall(&a,sizeof a);
        require(a.tag==magic && a.seq==seq && a.items==expected);return a.work;
    }
    void identify(Layer &l){
        auto &r=l.r;
        if(epoch!=duo_weight_epoch() || (records[r.layer].address&&records[r.layer].address!=l.w[2].data)){
            drop(0);epoch=duo_weight_epoch();
        }
    }
    static u32 count(const Request &r){
        size_t bytes=span(r,0)+span(r,1)+span(r,2);
        require(bytes>0);
        return std::min<size_t>(r.count,((size_t(10)<<30)/40)/bytes);
    }
    void load_bank(Layer &l,bool persistent=false){
        auto &r=l.r;
        if(s.h==bad){
            auto mode=option("EX9_LINK");
            auto from=endpoint(mode,false),to=endpoint(mode,true);from.sin_port=0;
            s.h=socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);require(s.h!=bad);
            s.options(1800);
            if(option("EX9_NAT")!="bridge")require(::bind(s.h,(sockaddr*)&from,sizeof from)==0);
            require(::connect(s.h,(sockaddr*)&to,sizeof to)==0);
            s.options(10000);Request ping;
            if(persistent && can_resume())ping.tasks=resume_v1;
            begin(ping,ECHO);
            resume=ack(0)==resume_v1 && ping.tasks==resume_v1;
            fprintf(stderr,"EX9 weight_resume=%d\n",int(resume));
        }
        Request load=r;load.count=count(r);
        require(load.count>0);
        auto a=us();
        if(resume && persistent){
            const auto total=bank_size(load);
            Identity key{};
            for(int i=0;i<3;i++){
                require(l.w[i].stride==span(load,i));
                key[i]=digest(l.w[i].data,span(load,i)*load.count);
            }
            begin(load,RESUME);
            s.sendall(key.data(),sizeof key);
            const size_t offset=ack(0);
            require(offset<=total);
            size_t skip=offset;
            for(int i=0;i<3;i++){
                const auto n=span(load,i)*load.count;
                const auto prefix=std::min(n,skip);
                if(n>prefix)s.sendall(l.w[i].data+prefix,n-prefix);
                skip-=prefix;
            }
            ack(load.count);
            fprintf(stderr,"EX9 layer=%u resident=%u preload_us=%lld reused_bytes=%zu sent_bytes=%zu\n",
                    r.layer,load.count,(long long)(us()-a),offset,total-offset);
            return;
        }
        begin(load,LOAD);
        for(int i=0;i<3;i++){
            auto &w=l.w[i];
            if(w.stride==span(r,i))s.sendall(w.data,span(r,i)*load.count);
            else for(u32 e=0;e<load.count;e++)s.sendall(w.data+e*w.stride,span(r,i));
        }
        ack(load.count);
        fprintf(stderr,"EX9 layer=%u resident=%u preload_us=%lld\n",r.layer,load.count,(long long)(us()-a));
    }
    u32 run(Request r,Batch &peer){
        r.tokens=peer.n;r.tasks=u32(peer.jobs.size());
        peer.out.resize(r.dim*r.tokens);
        auto &timer=timing[r.layer][r.tokens>64];
        auto started=us();
        try{
        begin(r,RUN);
        s.sendall(peer.jobs.data(),peer.jobs.size()*sizeof(Route));s.sendall(peer.tile.data(),peer.tile.size());s.sendall(peer.x.data(),peer.x.size());
        auto work=ack(peer.out.size());s.readall(peer.out.data(),peer.out.size()*4);
        for(auto f:peer.out)require(std::isfinite(f));
        timer.observe(us()-started);
        if(getenv("EX9_VK_TEST"))fprintf(stderr,"EX9 next_rpc_ms=%d\n",timer.millis());
        return work;
        }catch(...){timer.failed();throw;}
    }
};
static std::mutex guard;
static Channel link5;
static int bits(ggml_tensor *w){
    return w->type==GGML_TYPE_Q4_K?4:w->type==GGML_TYPE_Q5_K?5:w->type==GGML_TYPE_Q6_K?6:0;
}
static Mat view(ggml_tensor *w,size_t offset=0){
    return {(const Byte*)w->data+offset,w->nb[2],u32(bits(w))};
}
struct Slot {
    Batch all,local,peer;
    unsigned hist[9]{};
    int64_t pack=0;
    void prepare(ggml_tensor *dst,const Request &r,u32 pos,u32 n,u32 cached){
        int64_t a=us();
        auto x=dst->src[0],ids=dst->src[1],scores=dst->src[2];
        all.n=n;all.jobs.clear();all.x.assign(n*qsize(r.dim),0);
        std::array<unsigned,512> counts{};all.tile.fill(0);GGML_ASSERT(r.count<=512);
        std::fill(hist,hist+9,0);
        for(u32 t=0;t<n;t++){
            auto row=(const float*)((Byte*)x->data+x->nb[1]*(pos+t));
            quantize_row_q8_K_ref(row,all.x.data()+qsize(r.dim)*t,r.dim);
            unsigned eligible=0;
            for(u32 k=0;k<8;k++){
                u32 e;float score;
                memcpy(&e,(Byte*)ids->data+(pos+t)*ids->nb[1]+k*ids->nb[0],4);
                memcpy(&score,(Byte*)scores->data+(pos+t)*scores->nb[2]+k*scores->nb[1],4);
                GGML_ASSERT(e<r.count);
                if(eligible==k && e<cached)++eligible;
                all.tile[e]=(++counts[e]>=8);
                all.jobs.push_back({t,e,score});
            }
            hist[eligible]++;
        }
        pack=us()-a;
    }
    void split(u32 cached,int k){
        local.n=peer.n=all.n;local.jobs.clear();peer.jobs.clear();
        local.tile=peer.tile=all.tile;
        local.x=peer.x=all.x;
        int taken=0;u32 previous=0;
        for(auto j:all.jobs){
            if(j.token!=previous){previous=j.token;taken=0;}
            if(j.expert<cached&&taken<k){peer.jobs.push_back(j);taken++;}
            else {taken=8;local.jobs.push_back(j);}
        }
    }
};
struct Flight {
    Batch peer,local,all;
    bool calibrate=false;
    u32 layer=0,dim=0;
    uint64_t epoch=0;
    unsigned hist[9]{};
    double attention=0;
    int64_t ref=0,pack=0,window=0;
    int64_t net=0,acer=0,sent_at=0;
    std::future<void> future;
    ~Flight(){ if(future.valid()) future.wait(); }
};
// Single producer, single RPC in flight. A task owns its Batch until
// completion, including when a graph is aborted before its join node.
class Transport {
    std::mutex m;
    std::condition_variable cv;
    std::packaged_task<void()> slot;
    bool stop=false;
    std::thread io;
    void run(){
        for(;;){
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock,[this]{return stop||slot.valid();});
                if(!slot.valid())return;
                task=std::move(slot);
            }
            task();
        }
    }
public:
    Transport():io([this]{run();}){}
    ~Transport(){
        { std::lock_guard<std::mutex> lock(m); stop=true; }
        cv.notify_one();
        io.join();
    }
    std::future<void> submit(Flight *job,Request r){
        std::packaged_task<void()> task([job,r]{
            auto a=us();job->sent_at=a;
            job->acer=link5.run(r,job->peer);
            job->net=us()-a;
        });
        return enqueue(std::move(task));
    }
    std::future<void> enqueue(std::packaged_task<void()> task){
        auto f=task.get_future();
        { std::lock_guard<std::mutex> lock(m); GGML_ASSERT(!slot.valid());slot=std::move(task); }
        cv.notify_one();
        return f;
    }
};
static Transport &transport(){static Transport t;return t;}
// Single I/O lane for LOAD and RUN. Never lend ggml memory to async I/O.
// An abort or model unload may invalidate a view while sendall is running.
struct Upload {
    std::future<void> active;
    unsigned layer=0,n=0;
    uint64_t epoch=0;
    const Byte *address=nullptr; // identity only
    bool poll(){
        if(!active.valid())return true;
        if(active.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return false;
        try{
            active.get();
            if(epoch!=duo_weight_epoch()){link5.drop(0);return true;}
            auto &record=link5.records[layer];
            record.address=address;record.cached=n;
            fprintf(stderr,"EX9 load_commit layer=%u resident=%u\n",layer,n);
        }catch(...){link5.drop();fprintf(stderr,"EX9 load_failure layer=%u mode=fallback\n",layer);}
        return true;
    }
    void start(const Layer &l){
        auto a=us();epoch=link5.epoch;layer=l.r.layer;
        n=Channel::count(l.r);require(n>0);
        address=l.w[2].data;
        active=transport().enqueue(std::packaged_task<void()>([l,generation=epoch,count=n]{
            const auto start=us();
            std::array<std::vector<Byte>,3> owned;
            Layer bank{};bank.r=l.r;
            size_t bytes=0;
            for(int i=0;i<3;i++){
                if(duo_weight_epoch()!=generation)return;
                const size_t stride=span(l.r,i);
                owned[i].resize(stride*count);
                bytes+=owned[i].size();
                for(unsigned e=0;e<count;e++){
                    // Borrow only for one expert. No allocation, hashing or socket I/O under this lock.
                    if(!duo_weight_acquire(generation))return;
                    memcpy(owned[i].data()+stride*e,l.w[i].data+l.w[i].stride*e,stride);
                    duo_weight_release();
                }
                bank.w[i]={owned[i].data(),stride,l.r.bits[i]};
            }
            if(duo_weight_epoch()!=generation)return;
            fprintf(stderr,"EX9 load_staged layer=%u staging_us=%lld bytes=%zu\n",l.r.layer,(long long)(us()-start),bytes);
            link5.load_bank(bank,true);
        }));
        fprintf(stderr,"EX9 load_async layer=%u enqueue_us=%lld\n",layer,(long long)(us()-a));
    }
};
static Upload upload;
struct Pending {
    std::shared_ptr<Flight> job;
    Layer layer;
    ggml_tensor *parent=nullptr;
    int64_t start=0,launched=0,local=0,pack=0;
    int k=0; u32 kind=0; bool boundary=false;

};
static Pending pending;
// At most one outstanding RUN. A late reply keeps only its own buffers.
// Do not dereference graph or weight pointers after the callback returns.
static std::shared_ptr<Flight> retired;
static bool ready(Flight &f){
    return f.future.wait_for(std::chrono::seconds(0))==std::future_status::ready;
}
static void validate(Flight &f) {
    auto &rec=link5.records[f.layer];
    if(f.epoch!=duo_weight_epoch() || !rec.cached)return;
    const auto n=f.peer.n;
    std::vector<float> joined(f.all.out.size());
    combine(f.local,f.peer,joined.data(),f.dim);
    float worst=0;
    for(size_t i=0;i<joined.size();++i){
        float y=f.all.out[i];
        require(std::isfinite(y) && std::isfinite(joined[i]));
        worst=std::max(worst,std::abs(joined[i]-y)/(1+std::abs(y)));
    }
    require(worst<=0.0001f);
    auto &p=rec.p[n];
    p={f.attention,double(f.ref),double(f.acer)/f.peer.jobs.size(),
       double(std::max<int64_t>(0,f.net-f.acer)),double(f.pack),double(f.window)};
    rec.ready[n]=true;
    fprintf(stderr,"EX9 validated layer=%u tokens=%u error=%g local_ref_us=%lld next_limit=%d async=1\n",
            f.layer,n,worst,(long long)f.ref,p.limit(f.hist,n*8,n,true));
}
static bool harvest(){
    if(!retired)return true;
    if(!ready(*retired))return false;
    auto f=std::move(retired);
    try {
        f->future.get();
        if(f->calibrate) validate(*f);
        else if(f->epoch==duo_weight_epoch()){
            auto &p=link5.records[f->layer].p[f->peer.n];
            p.peer_unit=std::max(p.peer_unit,double(f->acer)/f->peer.jobs.size());
            p.cap=std::max(1,int(f->peer.jobs.size()/f->peer.n)-1);
            p.fixed=std::max(p.fixed,double(f->net-f->acer));
        }
        fprintf(stderr,"EX9 retired layer=%u net_us=%lld calibrated=%d\n",f->layer,(long long)f->net,int(f->calibrate));
    } catch(...) {
        link5.drop();
        fprintf(stderr,"EX9 retired layer=%u mode=fallback\n",f->layer);
    }
    return true;
}
static bool tracked(const ggml_tensor *w){
    return w && w->data && w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
           ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
// Only descriptors are queued. The transport owns at most one staging bank.
// All socket users and completion publication share the graph's guard.
class Warmup {
    std::condition_variable changed;
    std::vector<Layer> banks;
    uint64_t generation=0;
    bool stop=false;
    std::thread thread;
    void run(){
        std::unique_lock<std::mutex> hold(guard);
        while(!stop){
            changed.wait(hold,[this]{return stop||!banks.empty();});
            if(stop)break;
            if(generation!=duo_weight_epoch()){banks.clear();continue;}
            if(!pending.job && upload.poll() && harvest()){
                if(us()<link5.retry){banks.clear();continue;}
                try{
                    auto &l=banks.back();
                    link5.identify(l);
                    if(generation!=link5.epoch){banks.clear();continue;}
                    if(link5.records[l.r.layer].cached){
                        banks.pop_back();
                        if(banks.empty())fprintf(stderr,"EX9 preload_complete\n");
                        continue;
                    }
                    upload.start(l);
                }catch(...){banks.clear();fprintf(stderr,"EX9 preload_cancelled\n");}
            }
            changed.wait_for(hold,std::chrono::milliseconds(3));
        }
    }
public:
    Warmup():thread([this]{run();}){}
    ~Warmup(){
        { std::lock_guard<std::mutex> hold(guard);stop=true; }
        changed.notify_one();
        thread.join();
    }
    void schedule(std::vector<Layer> layers){
        std::lock_guard<std::mutex> hold(guard);
        generation=duo_weight_epoch();
        banks=std::move(layers);
        fprintf(stderr,"EX9 preload_begin banks=%zu\n",banks.size());
        changed.notify_one();
    }
};
void preload(const llama_model &model) noexcept {
    try{
        if(!tile() || option("EX9_PRELOAD")=="off" ||
           (option("EX9_LINK")=="loop" && (option("EX9_TEST")=="local"||option("EX9_TEST")=="tiles")))return;
        std::vector<Layer> banks;
        // Last FFN normally sees only the output token. Other cases load on demand.
        for(int il=std::min<int>(128,int(model.hparams.n_layer())-1)-1;il>=0;--il){
            if(size_t(il)>=model.layers.size())continue;
            const auto &m=model.layers[il];
            auto down=m.ffn_down_exps, fused=m.ffn_gate_up_exps;
            auto gate=fused?fused:m.ffn_gate_exps, up=m.ffn_up_exps;
            if(!m.ffn_gate_inp || !tracked(down))continue;
            auto h=down->ne[0],d=down->ne[1],e=down->ne[2];
            if(d<256||d>4096||d%256||h<256||h>2048||h%256||e<8||e>512)continue;
            auto valid=[&](ggml_tensor *w,int64_t a,int64_t b){
                return tracked(w)&&bits(w)&&ggml_is_contiguous(w)&&w->ne[0]==a&&w->ne[1]==b&&w->ne[2]==e&&w->ne[3]==1;
            };
            if(!valid(down,h,d)||!valid(gate,d,fused?2*h:h)||(!fused&&!valid(up,d,h)))continue;
            Layer l{};l.r.layer=il;l.r.ff=h;l.r.dim=d;l.r.count=e;
            l.w[0]=view(gate);l.w[1]=fused?view(gate,gate->nb[1]*h):view(up);l.w[2]=view(down);
            for(int i=0;i<3;i++)l.r.bits[i]=l.w[i].bits;
            banks.push_back(l);
        }
        if(banks.empty())return;
        transport(); // join scheduler before transport at process exit
        static Warmup scheduler;
        scheduler.schedule(std::move(banks));
    }catch(...){fprintf(stderr,"EX9 preload_unavailable\n");}
}
static void finish(ggml_tensor *dst,int ith,int,void*){
    if(ith)return;
    std::lock_guard<std::mutex> hold(guard);
    auto src=dst->src[0];
    auto &p=pending;
    if(!p.job){memcpy(dst->data,src->data,ggml_nbytes(src));return;}
    GGML_ASSERT(src==p.parent);
    auto &l=p.layer;
    auto &f=*p.job;
    const auto local_start=us();
    f.window=local_start-p.launched;
    auto *y=(float*)dst->data;
    if(!f.calibrate)eval(l,f.local);
    p.local=us()-local_start;
    if(f.calibrate){
        const auto a=us();
        eval(l,f.all);
        f.ref=us()-a;
        // The CPU reference contains all routed contributions. Reuse its
        // suffix instead of running the local half of calibration twice.
        if(!f.all.parts.empty()){
            unsigned sent[128]{};
            for(auto &j:f.peer.jobs)++sent[j.token];
            size_t k=0;
            f.local.parts.resize(f.local.jobs.size()*l.r.dim);
            for(size_t i=0;i<f.all.jobs.size();i++){
                if(i%8<sent[f.all.jobs[i].token])continue;
                memcpy(f.local.parts.data()+k++*l.r.dim,f.all.parts.data()+i*l.r.dim,l.r.dim*sizeof(float));
            }
            GGML_ASSERT(k==f.local.jobs.size());
            if(!k)f.local.out.assign(f.all.out.size(),0);
        }else eval(l,f.local);
        p.local=us()-local_start;
        // Never expose a calibration result to a graph consumer.
        memcpy(y,f.all.out.data(),f.all.out.size()*sizeof(float));
    }
    const auto before=us();
    bool late=!ready(f);
    bool fallback=false;
    if(!late){
        try {
            f.future.get();
            if(f.calibrate)validate(f);
        }catch(...){
            link5.drop();fallback=true;
        }
    }
    int64_t rescue=0;
    Batch prefix;
    if(!f.calibrate && (late || fallback)){
        auto a=us();
        // IO owns peer.out. No access to its mutable fields until ready.
        prefix.jobs=f.peer.jobs; prefix.tile=f.peer.tile;
        prefix.x=f.peer.x; prefix.n=f.peer.n;
        // Each rescue thread stops between expert groups if the original
        // reply arrives. Only the graph thread consumes the future.
        if(late && cpu_only(l)){
            fprintf(stderr,"EX9 rescue_interruptible layer=%u\n",l.r.layer);
            prefix.out.assign(size_t(prefix.n)*l.r.dim,0.f);
            bool complete=eval_tiles(l,prefix,[&]{return ready(f);});
            if(!complete || ready(f)){
                late=false;
                try{ f.future.get(); }
                catch(...){
                    link5.drop();fallback=true;
                    if(!complete)eval(l,prefix);
                }
            }
        }else eval(l,prefix);
        rescue=us()-a;
    }
    const auto after=us();
    if(!f.calibrate)combine(f.local,late||fallback?prefix:f.peer,y,l.r.dim);
    const auto merge=us()-after;
    if(!late&&!fallback&&!f.calibrate){
        auto &plan=link5.records[l.r.layer].p[f.peer.n];
        plan.overlap=.5*plan.overlap+.5*f.window;
        plan.peer_unit=.75*plan.peer_unit+.25*double(f.acer)/f.peer.jobs.size();
        plan.fixed=.75*plan.fixed+.25*std::max<int64_t>(0,f.net-f.acer);
        auto cost=p.launched-p.start+p.local+after-before+merge;
        if(rescue>0)plan.cap=std::max(1,p.k-1);
        else if(plan.cap<8 && f.net*2<f.window+p.local)++plan.cap;
        if(rescue>0)plan.overhead=.75*plan.overhead+.25*(p.pack+merge+rescue);
        else if(cost>=plan.all_cpu)plan.overhead+=cost-plan.all_cpu+0.05*plan.all_cpu;
    }
    const auto id=(l.r.layer+unsigned(p.boundary)) & 127;
    const auto net=late?int64_t(0):f.net, acer=late?int64_t(0):f.acer;
    const auto overlap = (late||fallback) ? int64_t(0) : std::max<int64_t>(0,
        std::min(stamp[id]+attn_us[id],f.sent_at+net)-std::max(stamp[id],f.sent_at));
    const auto lower=std::max<int64_t>(0,std::min(overlap,acer-(net-overlap)-2));
    const char *mode=fallback?"fallback":late?(f.calibrate?"calibrate_late":"late_local"):f.calibrate?"calibrate_async":"pipeline";
    fprintf(stderr,"EX9 layer=%u type=%s tokens=%u tasks=%zu limit=%d pack_us=%lld net_us=%lld acer_us=%lld local_us=%lld next_attention_hc_us=%lld prejoin_us=%lld boundary=%d overlap_us=%lld compute_min_us=%lld wait_us=0 poll_validate_us=%lld rescue_us=%lld merge_us=%lld mode=%s\n",
        l.r.layer,p.kind?"delta":"full",f.peer.n,f.peer.jobs.size(),p.k,(long long)p.pack,(long long)net,(long long)acer,(long long)p.local,
        (long long)attn_us[id],(long long)f.window,int(p.boundary),(long long)overlap,(long long)lower,(long long)(after-before-rescue),(long long)rescue,(long long)merge,mode);
    if(late)retired=std::move(p.job);
    else p.job.reset();
}
static void compute(ggml_tensor *dst,int ith,int,void *arg){
    if(ith)return;
    std::lock_guard<std::mutex> hold(guard);
    if(pending.job){
        // Graph was cancelled before its join. No validation possible.
        pending.job->calibrate=false;
        retired=std::move(pending.job);
    }
    bool available=upload.poll() && harvest();
    const bool defer=(uintptr_t(arg)&512)!=0;
    u32 il=(uintptr_t(arg)&255)/2,kind=uintptr_t(arg)%2;
    auto down=dst->src[3],g=dst->src[4],up=dst->src[5];
    Layer l;auto &r=l.r;
    // Two live models may share the global storage epoch. Assign a distinct
    // serial on every source change, even if their layer IDs match.
    struct Source {uint64_t epoch=0,serial=0; const void *gate=nullptr,*up=nullptr,*down=nullptr;};
    static Source sources[128];
    static uint64_t serial=0;
    auto &source=sources[il];
    auto epoch=duo_weight_epoch();
    if(!tracked(down)||!tracked(g)||(up&&!tracked(up))||source.epoch!=epoch||
       source.gate!=g->data||source.up!=(up?up->data:nullptr)||source.down!=down->data)
        source={epoch,++serial,g->data,up?up->data:nullptr,down->data};
    l.generation=source.serial;
    r.layer=il;r.dim=dst->ne[0];r.ff=down->ne[0];r.count=down->ne[2];
    l.w[0]=view(g);l.w[1]=up?view(up):view(g,g->nb[1]*r.ff);l.w[2]=view(down);
    for(int i=0;i<3;i++)r.bits[i]=l.w[i].bits;
    u32 tokens=dst->ne[1],chunk=defer?tokens:(tile()==64?64:128);
    const bool diagnostic=option("EX9_LINK")=="loop" && option("EX9_TEST")=="split";
    auto &ch=link5;auto &state=ch.records[il];
    double before=stamp[il]?double(attn_us[il]?attn_us[il]:us()-stamp[il])/tokens:0;
    stamp[il]=0;
    if(available && tokens>=(defer?16u:32u) && us()>=ch.retry && !(option("EX9_LINK")=="loop" && option("EX9_TEST")=="local")){
        try{
            ch.identify(l);
            if(!state.cached){
                if(uintptr_t(arg)&2048){
                    if(tracked(down)&&tracked(g)&&(!up||tracked(up)))upload.start(l);
                    available=false;
                }else{
                    // Standalone preflight must check the peer before installation.
                    ch.load_bank(l);
                    state.address=l.w[2].data; state.cached=Channel::count(r);
                }
            }
        }catch(...){ch.drop();fprintf(stderr,"EX9 unavailable, local fallback\n");}
    }
    Slot slots[2];
    slots[0].prepare(dst,r,0,std::min(chunk,tokens),state.cached);
    for(u32 pos=0,idx=0;pos<tokens;pos+=chunk,idx++){
        auto &s=slots[idx%2];const u32 n=s.all.n;
        auto prefetch=[&]{
            if(pos+n<tokens)slots[1-idx%2].prepare(dst,r,pos+n,std::min(chunk,tokens-pos-n),state.cached);
        };
        auto output=(float*)dst->data+pos*r.dim;
        const int bucket=n;
        auto &p=state.p[bucket];
        bool eligible=available && state.cached && (n>=(defer?16u:32u)&&n<=128);
        if(!available)fprintf(stderr,"EX9 layer=%u mode=%s\n",il,upload.active.valid()?"loading_local":"busy_local");
        bool calibrate=eligible&&!state.ready[bucket];
        if(defer && before>0 && state.ready[bucket])p.attention=.75*p.attention+.25*before*n;
        int k=!eligible?0:calibrate?4:diagnostic?4:p.limit(s.hist,n*8,n,defer);
        if(eligible && !calibrate && k==0 && ++state.skipped[bucket]>=unsigned(interval("EX9_REPROBE",32))){
            state.ready[bucket]=false;calibrate=true;k=4;
            fprintf(stderr,"EX9 peer_reprobe layer=%u tokens=%u\n",il,n);
        }
        if(k)state.skipped[bucket]=0;
        auto start_time=us();
        s.split(state.cached,k);
        auto pack=s.pack+us()-start_time;
        if(s.peer.jobs.empty()){
            eval(l,s.all);
            memcpy(output,s.all.out.data(),s.all.out.size()*4);
            fprintf(stderr,"EX9 layer=%u type=%s tokens=%u local_only_us=%lld pack_us=%lld\n",il,kind?"delta":"full",n,(long long)(us()-start_time),(long long)pack);
            prefetch();continue;
        }
        int64_t net=0,acer=0,local=0,wait=0,merge=0,ref=0;
        bool failure=false;
        try{
            auto job=std::make_shared<Flight>();
            std::swap(job->peer,s.peer);
            job->future=transport().submit(job.get(),r);
            if(defer&&n==tokens){
                job->layer=il;job->dim=r.dim;job->epoch=ch.epoch;
                job->calibrate=calibrate;
                if(calibrate){
                    job->all=std::move(s.all);job->attention=before*n;
                    std::copy(s.hist,s.hist+9,job->hist);
                    job->pack=pack;
                }
                // The part node is a dependency token until finish(). It has
                // no numerical consumers except the corresponding join.
                // Launch the next attention *before* doing local experts.
                job->local=std::move(s.local);
                pending={job,l,dst,start_time,us(),0,pack,k,kind,(uintptr_t(arg)&1024)!=0};
                continue;
            }
            auto a=us();eval(l,s.local);local=us()-a;
            prefetch();
            a=us();job->future.get();wait=us()-a;
            net=job->net;acer=job->acer;
            std::swap(job->peer,s.peer);
            a=us();
            combine(s.local,s.peer,output,r.dim);
            merge=us()-a;
            auto elapsed=us()-start_time;
            if(calibrate){
                a=us();eval(l,s.all);ref=us()-a;
                float worst=0;
                for(size_t i=0;i<s.all.out.size();i++){
                    float y=s.all.out[i];require(std::isfinite(y)&&std::isfinite(output[i]));
                    worst=std::max(worst,std::abs(output[i]-y)/(1+std::abs(y)));
                    output[i]=y;
                }
                require(worst<=0.0001f);
                p={before*n,double(ref),double(acer)/s.peer.jobs.size(),double(std::max<int64_t>(0,net-acer)),
                   double(std::max<int64_t>(merge,elapsed-std::max(net,local)))};
                state.ready[bucket]=true;
                fprintf(stderr,"EX9 validated layer=%u tokens=%u error=%g local_ref_us=%lld next_limit=%d\n",il,n,worst,(long long)ref,p.limit(s.hist,n*8,n,defer));
            }else if(!diagnostic){
                p.peer_unit=.75*p.peer_unit+.25*double(acer)/s.peer.jobs.size();
                p.fixed=.75*p.fixed+.25*std::max<int64_t>(0,net-acer);
                if(elapsed>=p.all_cpu)p.overhead+=elapsed-p.all_cpu+0.05*p.all_cpu;
            }
        }catch(...){
            ch.drop();failure=true;
            eval(l,s.all);memcpy(output,s.all.out.data(),s.all.out.size()*4);
            prefetch();
        }
        fprintf(stderr,"EX9 layer=%u type=%s tokens=%u tasks=%zu limit=%d pre_moe_us=%.0f pack_us=%lld net_us=%lld acer_us=%lld local_us=%lld wait_us=%lld merge_us=%lld mode=%s\n",
            il,kind?"delta":"full",n,s.peer.jobs.size(),k,before*n,(long long)pack,(long long)net,(long long)acer,(long long)local,
            (long long)wait,(long long)merge,failure?"fallback":calibrate?"calibrate":"split");
    }
}
ggml_tensor *build(ggml_context *c,ggml_tensor *x,ggml_tensor *ids,ggml_tensor *scores,ggml_tensor *gate,ggml_tensor *up,ggml_tensor *down,ggml_tensor *fused,int il,bool rec,ggml_cgraph *graph){
    if(option("EX9_LINK")=="loop" && option("EX9_TEST")=="tiles")return nullptr;
    if(!active()||il<0||il>=128||!down||(!fused&&(!gate||!up))||x->ne[1]<(graph&&ahead?16:32))return nullptr;
    auto d=x->ne[0],n=x->ne[1],h=down->ne[0],e=down->ne[2];
    if(d<256||d>4096||d%256||h<256||h>2048||h%256||e<8||e>512||x->type!=GGML_TYPE_F32||x->nb[0]!=4||
       x->ne[2]!=1||x->ne[3]!=1||ids->type!=GGML_TYPE_I32||ids->ne[0]!=8||ids->ne[1]!=n||
       scores->type!=GGML_TYPE_F32||scores->ne[0]!=1||scores->ne[1]!=8||scores->ne[2]!=n)return nullptr;
    auto valid=[&](ggml_tensor *w,int64_t a,int64_t b){
        return bits(w)&&w->ne[0]==a&&w->ne[1]==b&&w->ne[2]==e&&w->ne[3]==1&&ggml_is_contiguous(w)&&
            (!w->buffer||ggml_backend_buffer_is_host(w->buffer));
    };
    if(!valid(down,h,d)||(fused?!valid(fused,d,2*h):(!valid(gate,d,h)||!valid(up,d,h))))return nullptr;
    ggml_tensor *args[]={x,ids,scores,down,fused?fused:gate,up};
    bool defer=graph&&ahead&&n>=16&&n<=128;
    auto *part=ggml_custom_4d(c,GGML_TYPE_F32,d,n,1,1,args,fused?5:6,compute,1,(void*)uintptr_t(2*il+rec+(graph?2048:0)+(defer?(ahead->boundary?1536:512):0)));
    if(!defer)return part;
    ggml_build_forward_expand(graph,part);
    auto *next_input=ahead->make();
    ggml_tensor *join[]={part,next_input,down,fused?fused:gate,up};
    return ggml_custom_4d(c,GGML_TYPE_F32,d,n,1,1,join,fused?4:5,finish,1,nullptr);
}
}
