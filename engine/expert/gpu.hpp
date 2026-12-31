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
#define EXVK(F) F(CreateInstance) F(DestroyInstance) F(EnumeratePhysicalDevices) F(GetPhysicalDeviceProperties) F(GetPhysicalDeviceQueueFamilyProperties) F(GetPhysicalDeviceMemoryProperties) F(CreateDevice) F(DestroyDevice) F(GetDeviceQueue) F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(AllocateMemory) F(FreeMemory) F(BindBufferMemory) F(MapMemory) F(UnmapMemory) F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines) F(DestroyPipeline) F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(ResetCommandPool) F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdPushConstants) F(CmdDispatch) F(QueueSubmit) F(CreateFence) F(DestroyFence) F(WaitForFences) F(ResetFences) F(CmdPipelineBarrier)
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
    VkDescriptorSet sets[1]{};
    VkCommandPool cmds{};
    VkCommandBuffer cmd{};
    u32 maxRange=0;
    struct Buffer {VkBuffer buf{};VkDeviceMemory mem{};void *p=nullptr;size_t len=0;};
    Buffer buffers[7]{};
    VkFence fence{};
    bool subgroup=false;
    uint64_t generation=0;
    u32 layer=~0u;
    std::array<int,512> ids{};
    u32 slots=0;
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
            if(fence)DestroyFence(dev,fence,nullptr);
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

#undef EXLOAD
        VkInstanceCreateInfo create{};create.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;
        auto versionFn=reinterpret_cast<PFN_vkEnumerateInstanceVersion>(SYM("vkEnumerateInstanceVersion"));
        uint32_t version=VK_API_VERSION_1_0;
        if(versionFn)ok(versionFn(&version));
        app.apiVersion=std::min(version,uint32_t(VK_API_VERSION_1_1));create.pApplicationInfo=&app;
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
        VkPhysicalDeviceProperties props;GetPhysicalDeviceProperties(gpu,&props);
        auto prop2=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(SYM("vkGetPhysicalDeviceProperties2"));
#undef SYM
        if(prop2 && app.apiVersion>=VK_API_VERSION_1_1 && props.apiVersion>=VK_API_VERSION_1_1 && !getenv("EX9_VK_PORTABLE")){
            VkPhysicalDeviceSubgroupProperties sg{};sg.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 info{};info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;info.pNext=&sg;
            prop2(gpu,&info);
            subgroup=(sg.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)&&(sg.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        }
        fprintf(stderr,"EX9 Vulkan subgroup=%d fused=1\n",int(subgroup));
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
        VkDescriptorSetLayoutBinding bindings[7]{};
        for(u32 i=0;i<7;i++)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{};li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=7;li.pBindings=bindings;
        ok(CreateDescriptorSetLayout(dev,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,24};
        VkPipelineLayoutCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount=1;pi.pSetLayouts=&layout;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&range;
        ok(CreatePipelineLayout(dev,&pi,nullptr,&pl));
        static const uint32_t code[]={
#include "gate.inc"
        };
        static const uint32_t fast[]={
#include "gate_sub.inc"
        };
        VkShaderModuleCreateInfo si{};si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize=subgroup?sizeof fast:sizeof code;si.pCode=subgroup?fast:code;ok(CreateShaderModule(dev,&si,nullptr,&shader));
        VkComputePipelineCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=shader;ci.stage.pName="main";ci.layout=pl;
        ok(CreateComputePipelines(dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};
        VkDescriptorPoolCreateInfo poolinfo{};poolinfo.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolinfo.maxSets=1;poolinfo.poolSizeCount=1;poolinfo.pPoolSizes=&ps;
        ok(CreateDescriptorPool(dev,&poolinfo,nullptr,&pool));
        VkDescriptorSetLayout layouts[]={layout};
        VkDescriptorSetAllocateInfo alloc{};alloc.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool=pool;alloc.descriptorSetCount=1;alloc.pSetLayouts=layouts;
        ok(AllocateDescriptorSets(dev,&alloc,sets));
        VkCommandPoolCreateInfo cp{};cp.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;cp.queueFamilyIndex=f;
        ok(CreateCommandPool(dev,&cp,nullptr,&cmds));
        VkCommandBufferAllocateInfo ca{};ca.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ca.commandPool=cmds;ca.commandBufferCount=1;
        ok(AllocateCommandBuffers(dev,&ca,&cmd));
        VkFenceCreateInfo fi{};fi.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        ok(CreateFence(dev,&fi,nullptr,&fence));
    }
    const float *run(const Layer &l,const Batch &b){
        const auto &r=l.r;
        const u32 n=u32(b.jobs.size());
        // Retain one layer. Fill slots lazily within the bounded mapped bank.
        size_t capacity=r.count;
        for(int m=0;m<3;m++)capacity=std::min(capacity,std::min<size_t>(maxRange,256u<<20)/span(r,m));
        if(!capacity)return nullptr;
        std::array<bool,512> used{};
        size_t missing=0,distinct=0;
        if(generation!=l.generation || layer!=r.layer || !l.generation){
            generation=l.generation;layer=r.layer;slots=0;ids.fill(-1);
        }
        for(const auto &j:b.jobs)if(!used.at(j.expert)){
            used[j.expert]=true;distinct++;missing+=ids[j.expert]<0;
        }
        if(distinct>capacity)return nullptr;
        if(slots+missing>capacity){ids.fill(-1);slots=0;}
        for(int m=0;m<3;m++)ensure(buffers[m],capacity*span(r,m));
        ensure(buffers[3],b.x.size());ensure(buffers[4],n*16);
        ensure(buffers[5],size_t(n)*(r.ff/256)*260);ensure(buffers[6],size_t(n)*r.dim*4);
        memcpy(buffers[3].p,b.x.data(),b.x.size());
        std::vector<std::array<u32,4>> jobs;
        jobs.reserve(n);
        size_t copied=0;
        for(u32 k=0;k<n;k++){
            const auto &j=b.jobs[k];
            auto &slot=ids.at(j.expert);
            if(slot<0){
                slot=int(slots++);
                for(int m=0;m<3;m++){
                    auto len=span(r,m);
                    memcpy((Byte*)buffers[m].p+len*slot,l.w[m].data+j.expert*l.w[m].stride,len);
                    copied+=len;
                }
            }
            jobs.push_back({j.token,u32(slot),k,0});
        }
        // Group routes by expert for locality, restore original order in the shader.
        std::sort(jobs.begin(),jobs.end(),[](auto &a,auto &b){return a[1]<b[1];});
        memcpy(buffers[4].p,jobs.data(),n*16);
        if(getenv("EX9_VK_TEST"))fprintf(stderr,"EX9 Vulkan layer=%u copied_bytes=%zu slots=%u\n",layer,copied,slots);
        ok(ResetCommandPool(dev,cmds,0));
        for(u32 i=0;i<7;i++){
            auto &buf=buffers[i];
            VkDescriptorBufferInfo info{buf.buf,0,buf.len};
            VkWriteDescriptorSet wr{};wr.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr.dstSet=sets[0];wr.dstBinding=i;wr.descriptorCount=1;
            wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr.pBufferInfo=&info;
            UpdateDescriptorSets(dev,1,&wr,0,nullptr);
        }
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        ok(BeginCommandBuffer(cmd,&begin));CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,nullptr);
        u32 params[]={r.dim,r.ff,r.bits[0],r.bits[1],r.bits[2],0};
        CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
        CmdDispatch(cmd,r.ff/256,n,1);
        VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        params[5]=1;
        CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
        CmdDispatch(cmd,r.dim/64,n,1);
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        ok(EndCommandBuffer(cmd));
        VkSubmitInfo sub{};sub.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;
        ok(ResetFences(dev,1,&fence));ok(QueueSubmit(queue,1,&sub,fence));
        ok(WaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));
        return (const float*)buffers[6].p;
    }
};
#undef EXVK
struct Decision {uint64_t generation=0;int selected=0;};
inline std::array<Decision,128> &decisions(){static std::array<Decision,128> a{};return a;}
inline bool &gpu_disabled(){static bool b=false;return b;}
inline bool cpu_only(const Layer &l){
    auto mode=getenv("EX9_GPU");
    auto &a=decisions().at(l.r.layer);
    return !mode || (strcmp(mode,"on")&&strcmp(mode,"auto")) || gpu_disabled() ||
           (a.generation==l.generation && a.selected<0);
}
}
