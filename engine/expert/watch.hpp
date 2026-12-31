#pragma once
namespace ex5 {
// The graph never waits for a driver call beyond the watchdog. A timed-out job
// keeps its own input, mappings and device, and may not start new host copies.
struct Result {std::vector<float> parts,sum;};
struct DeviceJob {
    std::unique_ptr<Vulkan> dev;
    std::atomic<bool> busy{false};
    bool ready=false;
};
inline DeviceJob &device_job(){static auto *v=new DeviceJob;return *v;}
inline int64_t &retry_at(){static int64_t t=0;return t;}
inline void reenable(){
    if(gpu_disabled() && us()>=retry_at() && !device_job().busy.load()){
        decisions()={};gpu_disabled()=false;
        fprintf(stderr,"EX9 Vulkan retry\n");
    }
}
inline Result submit_gpu(const Layer &l,const Batch &b,bool split,bool check){
    auto &v=device_job();
    require(!v.busy.load());
    const int limit=interval("EX9_WATCH_MS",v.ready?7500:25000);
    auto lease=std::make_shared<Lease>();
    Layer copy=l;copy.lease=lease;
    Batch input;input.jobs=b.jobs;input.n=b.n;input.x=b.x;
    std::promise<Result> promise;
    auto answer=promise.get_future();
    v.busy=true;
    try{
        std::thread([&v,check,layer=std::move(copy),in=std::move(input),split,p=std::move(promise)]()mutable{
            try{
                if(!v.dev){
                    if(getenv("EX9_VK_TEST")&&getenv("EX9_TEST_INIT_MS")){
                        static bool first=true;
                        if(first){first=false;std::this_thread::sleep_for(std::chrono::milliseconds(interval("EX9_TEST_INIT_MS",1)));}
                    }
                    v.dev.reset(new Vulkan);v.dev->init();
                }
                {
                    std::lock_guard<std::mutex> guard(layer.lease->lock);
                    require(!layer.lease->cancelled);
                }
                auto y=v.dev->run(layer,in,split);
                Result result;
                if(y){
                    auto count=in.jobs.size()*layer.r.dim;
                    if(check)result.parts.assign(y,y+count);
                    result.sum.assign(y+count,y+count+in.n*layer.r.dim);
                }
                v.ready=true;
                v.busy=false;
                p.set_value(std::move(result));
            }catch(...){
                p.set_exception(std::current_exception());
                if(v.dev && v.dev->pending){
                    while(!v.dev->complete())std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                v.dev.reset();v.ready=false;v.busy=false;
            }
        }).detach();
    }catch(...){v.busy=false;throw;}
    if(answer.wait_for(std::chrono::milliseconds(limit))!=std::future_status::ready){
        std::lock_guard<std::mutex> hold(lease->lock);
        lease->cancelled=true;
        fprintf(stderr,"EX9 Vulkan watchdog timeout_ms=%d\n",limit);
        throw std::runtime_error("Vulkan timeout");
    }
    return answer.get();
}
}
