#pragma once
#define VK_NO_PROTOTYPES
#include "vk/vulkan_core.h"
#ifndef _WIN32
#include <dlfcn.h>
#else
#include <windows.h>
#endif
#include <memory>
#include <array>
namespace ex5 {
#define EXVK(F) F(CreateInstance) F(DestroyInstance) F(EnumeratePhysicalDevices) F(GetPhysicalDeviceProperties) F(GetPhysicalDeviceQueueFamilyProperties) F(GetPhysicalDeviceMemoryProperties) F(CreateDevice) F(DestroyDevice) F(GetDeviceQueue) F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(AllocateMemory) F(FreeMemory) F(BindBufferMemory) F(MapMemory) F(UnmapMemory) F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines) F(DestroyPipeline) F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(ResetCommandPool) F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdPushConstants) F(CmdDispatch) F(QueueSubmit) F(QueueWaitIdle)
class Vulkan {
#define EXDECL(n) PFN_vk##n n=nullptr;
    EXVK(EXDECL)
#undef EXDECL
    VkInstance instance{};
    VkDevice dev{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pl{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
    VkDescriptorPool pool{};
    VkDescriptorSet sets[2]{};
    VkCommandPool cmds{};
    VkCommandBuffer cmd{};
    u32 maxRange=0;
    struct Buffer {VkBuffer buf{};VkDeviceMemory mem{};void *p=nullptr;size_t len=0;};
    Buffer buffers[5]{};
    static void ok(VkResult r){require(r==VK_SUCCESS);}
    void clear(Buffer &b){
        if(b.p)UnmapMemory(dev,b.mem);
        if(b.buf)DestroyBuffer(dev,b.buf,nullptr);
        if(b.mem)FreeMemory(dev,b.mem,nullptr);
        b=Buffer{};
    }
    void ensure(Buffer &b,size_t n){
        if(b.len>=n)return;
        require(n&&n<=maxRange);
        clear(b);
        VkBufferCreateInfo info{};info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size=n;info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ok(CreateBuffer(dev,&info,nullptr,&b.buf));
        VkMemoryRequirements req;GetBufferMemoryRequirements(dev,b.buf,&req);
        VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        a.allocationSize=req.size;
        unsigned flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        u32 i=0;
        for(;i<mem.memoryTypeCount;i++)if((req.memoryTypeBits&(1u<<i))&&(mem.memoryTypes[i].propertyFlags&flags)==flags)break;
        require(i<mem.memoryTypeCount);a.memoryTypeIndex=i;
        ok(AllocateMemory(dev,&a,nullptr,&b.mem));ok(BindBufferMemory(dev,b.buf,b.mem,0));
        ok(MapMemory(dev,b.mem,0,n,0,&b.p));b.len=n;
    }
public:
    ~Vulkan(){
        if(dev){
            if(cmds)DestroyCommandPool(dev,cmds,nullptr);
            if(pool)DestroyDescriptorPool(dev,pool,nullptr);
            if(pipeline)DestroyPipeline(dev,pipeline,nullptr);
            if(shader)DestroyShaderModule(dev,shader,nullptr);
            if(pl)DestroyPipelineLayout(dev,pl,nullptr);
            if(layout)DestroyDescriptorSetLayout(dev,layout,nullptr);
            for(auto &b:buffers)clear(b);
            DestroyDevice(dev,nullptr);
        }
        if(instance)DestroyInstance(instance,nullptr);
    }
    void init(){
#ifdef _WIN32
        auto lib=LoadLibraryExW(L"vulkan-1.dll",nullptr,0x00000800);
#define SYM(name) GetProcAddress(lib,name)
#else
        auto lib=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
#define SYM(name) dlsym(lib,name)
#endif
        require(lib!=nullptr);
#define EXLOAD(n) n=reinterpret_cast<PFN_vk##n>(SYM("vk" #n)); require(n!=nullptr);
        EXVK(EXLOAD)
#undef SYM
#undef EXLOAD
        VkInstanceCreateInfo create{};create.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ok(CreateInstance(&create,nullptr,&instance));
        u32 count=0;ok(EnumeratePhysicalDevices(instance,&count,nullptr));require(count);
        std::vector<VkPhysicalDevice> devices(count);ok(EnumeratePhysicalDevices(instance,&count,devices.data()));
        VkPhysicalDevice gpu{};
        for(auto g:devices){
            VkPhysicalDeviceProperties props;GetPhysicalDeviceProperties(g,&props);
            if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !getenv("EX9_VK_TEST"))continue;
            fprintf(stderr,"EX9 Vulkan device=%s\n",props.deviceName);
            maxRange=props.limits.maxStorageBufferRange;gpu=g;break;
        }
        require(gpu!=nullptr);
        GetPhysicalDeviceMemoryProperties(gpu,&mem);
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,families.data());
        u32 f=0;for(;f<count;f++)if(families[f].queueFlags&VK_QUEUE_COMPUTE_BIT)break;
        require(f<count);float priority=1;
        VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueCount=1;qi.queueFamilyIndex=f;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        ok(CreateDevice(gpu,&di,nullptr,&dev));GetDeviceQueue(dev,f,0,&queue);
        VkDescriptorSetLayoutBinding bindings[4]{};
        for(u32 i=0;i<4;i++)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{};li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=4;li.pBindings=bindings;
        ok(CreateDescriptorSetLayout(dev,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,20};
        VkPipelineLayoutCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount=1;pi.pSetLayouts=&layout;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&range;
        ok(CreatePipelineLayout(dev,&pi,nullptr,&pl));
        static const uint32_t code[]={
#include "gate.inc"
        };
        VkShaderModuleCreateInfo si{};si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize=sizeof code;si.pCode=code;ok(CreateShaderModule(dev,&si,nullptr,&shader));
        VkComputePipelineCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=shader;ci.stage.pName="main";ci.layout=pl;
        ok(CreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};
        VkDescriptorPoolCreateInfo poolinfo{};poolinfo.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolinfo.maxSets=2;poolinfo.poolSizeCount=1;poolinfo.pPoolSizes=&ps;
        ok(CreateDescriptorPool(dev,&poolinfo,nullptr,&pool));
        VkDescriptorSetLayout layouts[]={layout,layout};
        VkDescriptorSetAllocateInfo alloc{};alloc.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool=pool;alloc.descriptorSetCount=2;alloc.pSetLayouts=layouts;
        ok(AllocateDescriptorSets(dev,&alloc,sets));
        VkCommandPoolCreateInfo cp{};cp.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;cp.queueFamilyIndex=f;
        ok(CreateCommandPool(dev,&cp,nullptr,&cmds));
        VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ca.commandPool=cmds;ca.commandBufferCount=1;
        ok(AllocateCommandBuffers(dev,&ca,&cmd));
    }
    const float* project(const Layer &l,const Batch &b,bool single=false){
        const auto &r=l.r;
        size_t rows=b.jobs.size()*r.ff;
        ensure(buffers[2],b.x.size());ensure(buffers[3],b.jobs.size()*sizeof(Route));ensure(buffers[4],rows*(single?4:8));
        memcpy(buffers[2].p,b.x.data(),b.x.size());
        std::array<int,512> ids{};ids.fill(-1);
        std::vector<u32> used;
        auto routes=static_cast<Route*>(buffers[3].p);
        for(size_t k=0;k<b.jobs.size();++k){
            auto j=b.jobs[k];
            auto &id=ids.at(j.expert);
            if(id<0){id=int(used.size());used.push_back(j.expert);}
            j.expert=id;routes[k]=j;
        }
        ok(ResetCommandPool(dev,cmds,0));
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        ok(BeginCommandBuffer(cmd,&begin));CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        for(u32 m=0;m<(single?1:2);m++){
            size_t len=span(r,m);
            ensure(buffers[m],len*used.size());
            for(u32 e=0;e<used.size();e++)memcpy((Byte*)buffers[m].p+len*e,l.w[m].data+used[e]*l.w[m].stride,len);
            for(u32 i=0;i<4;i++){
                auto &buf=buffers[i==0?m:i+1];
                VkDescriptorBufferInfo info{buf.buf,0,buf.len};
                VkWriteDescriptorSet wr{};wr.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr.dstSet=sets[m];wr.dstBinding=i;wr.descriptorCount=1;
                wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr.pBufferInfo=&info;
                UpdateDescriptorSets(dev,1,&wr,0,nullptr);
            }
            u32 params[]={r.dim/256,r.ff,r.bits[m],u32(bytes(r.bits[m])),u32(m*rows)};
            CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&sets[m],0,nullptr);
            CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
            CmdDispatch(cmd,r.ff/64,u32(b.jobs.size()),1);
        }
        ok(EndCommandBuffer(cmd));VkSubmitInfo sub{};sub.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;
        ok(QueueSubmit(queue,1,&sub,VK_NULL_HANDLE));ok(QueueWaitIdle(queue));
        return (const float*)buffers[4].p;
    }
};
#undef EXVK
inline bool &gpu_disabled(){static bool disabled=false;return disabled;}
inline std::array<int,256> &gpu_decisions(){static std::array<int,256> decision{};return decision;}
inline bool cpu_only(const Layer &l){
    // If gate+up fell back, eval() uses CPU tiles for the entire expert.
    const auto mode=getenv("EX9_GPU");
    return !mode || (strcmp(mode,"on") && strcmp(mode,"auto")) || gpu_disabled() ||
           gpu_decisions().at(l.r.layer*2)<0;
}
inline const float *project(const Layer &l,const Batch &b,bool single=false){
    static std::unique_ptr<Vulkan> gpu;
    auto &disabled=gpu_disabled();
    auto &decision=gpu_decisions();
    auto mode=getenv("EX9_GPU");
    if(disabled||!mode||(strcmp(mode,"on")&&strcmp(mode,"auto")))return nullptr;
    auto &active=decision.at(l.r.layer*2+single);
    if(active<0)return nullptr;
    try{
        if(!gpu){gpu.reset(new Vulkan);gpu->init();}
        auto begin=us();auto y=gpu->project(l,b,single);auto cost=us()-begin;
        auto total=b.jobs.size()*l.r.ff;
        for(size_t i=0;i<(single?1:2)*total;i++)require(std::isfinite(y[i]));
        if(!active){
            auto a=us();float worst=0;
            for(size_t k=0;k<b.jobs.size();k++){
                auto j=b.jobs[k];
                for(int m=0;m<(single?1:2);m++)for(u32 i=0;i<l.r.ff;i++){
                    float v=l.w[m].dot(l.r.dim,j.expert,i,b.x.data()+j.token*qsize(l.r.dim));
                    worst=std::max(worst,std::abs(v-y[m*total+k*l.r.ff+i])/(1+std::abs(v)));
                }
            }
            auto cpu=us()-a;
            active=worst<=0.0001f&&(strcmp(mode,"auto")||cost*threads()<cpu)?1:-1;
            fprintf(stderr,"EX9 Vulkan layer=%u projection=%s max_error=%g gpu_us=%lld cpu_1t_us=%lld selected=%d\n",l.r.layer,single?"down":"gate+up",worst,(long long)cost,(long long)cpu,active==1);
        }
        return active==1?y:nullptr;
    }catch(...){gpu.reset();disabled=true;fprintf(stderr,"EX9 Vulkan unavailable, using CPU\n");return nullptr;}
}
}
