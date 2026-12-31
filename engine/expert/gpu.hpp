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
#include <map>
namespace ex5 {
#define EXVK(F) F(EnumerateDeviceExtensionProperties) F(GetDeviceProcAddr) F(CreateInstance) F(DestroyInstance) F(EnumeratePhysicalDevices) F(GetPhysicalDeviceProperties) F(GetPhysicalDeviceQueueFamilyProperties) F(GetPhysicalDeviceMemoryProperties) F(CreateDevice) F(DestroyDevice) F(GetDeviceQueue) F(CreateBuffer) F(DestroyBuffer) F(GetBufferMemoryRequirements) F(AllocateMemory) F(FreeMemory) F(BindBufferMemory) F(MapMemory) F(UnmapMemory) F(CreateDescriptorSetLayout) F(DestroyDescriptorSetLayout) F(CreatePipelineLayout) F(DestroyPipelineLayout) F(CreateShaderModule) F(DestroyShaderModule) F(CreateComputePipelines) F(DestroyPipeline) F(CreateDescriptorPool) F(DestroyDescriptorPool) F(AllocateDescriptorSets) F(UpdateDescriptorSets) F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(ResetCommandPool) F(BeginCommandBuffer) F(EndCommandBuffer) F(CmdBindPipeline) F(CmdBindDescriptorSets) F(CmdPushConstants) F(CmdDispatch) F(QueueSubmit) F(CreateFence) F(DestroyFence) F(WaitForFences) F(ResetFences) F(CmdPipelineBarrier)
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
    struct Buffer {VkBuffer buf{};VkDeviceMemory mem{};void *p=nullptr;size_t len=0,allocated=0; std::shared_ptr<Byte> owner;};
    Buffer buffers[8]{};
    VkFence fence{};
    bool subgroup=false;
    // A second private mapping owns the same file pages independently of ggml.
    // Bind from the page boundary and pass the tensor displacement to GLSL.
    HostBytes alias(const Byte *p,size_t n,u32 &offset){
        HostBytes h;
#ifndef _WIN32
        if(!hostprops||!alignment||!p||n>maxRange)return h;
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while(std::getline(maps,line)){
            unsigned long lo,hi,file,inode;unsigned maj,minr;int pos=0;
            if(sscanf(line.c_str(),"%lx-%lx %*s %lx %x:%x %lu %n",&lo,&hi,&file,&maj,&minr,&inode,&pos)!=6||
                !inode||uintptr_t(p)<lo||uintptr_t(p)>=hi||n>hi-uintptr_t(p)||line[pos]!='/')continue;
            size_t page=size_t(sysconf(_SC_PAGESIZE)),start=file+uintptr_t(p)-lo;
            size_t delta=start%page,bytes=((delta+n+page-1)/page)*page;
            if(bytes>maxRange||delta%4)return h;
            int fd=open(line.c_str()+pos,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
            if(fd<0)return h;
            struct stat st{};
            bool same=!fstat(fd,&st)&&S_ISREG(st.st_mode)&&st.st_ino==inode&&
                st.st_dev==makedev(maj,minr)&&start+n<=size_t(st.st_size);
            void *q=same?mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,start-delta):MAP_FAILED;
            close(fd);
            if(q==MAP_FAILED)return h;
            h.ptr=std::shared_ptr<Byte>((Byte*)q,[bytes](Byte *a){munmap(a,bytes);});
            h.len=h.allocated=bytes;offset=u32(delta);break;
        }
#endif
        return h;
    }
    VkPhysicalDevice gpu{};
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory2{};
    PFN_vkGetMemoryHostPointerPropertiesEXT hostprops{};
    size_t alignment=0;
    bool budget=false;
    u32 heap=0;
    struct Bank {
        Buffer w[3];
        uint64_t generation=0,tick=0;
        size_t capacity=0;
        std::array<int,512> ids{};
        u32 slots=0;
        bool direct=false,paired=false;
        u32 offset[3]{},step[3]{};
        uint64_t touched[512]{};
    };
    uint64_t tick=0;
    std::map<u32,Bank> banks;
    static int setting(const char *key,int def,int hi){
        auto v=getenv(key);
        return v?int(std::max<long>(1,std::min<long>(hi,strtol(v,nullptr,10)))):def;
    }
    size_t resident()const{
        size_t bytes=0;
        for(auto &b:buffers)bytes+=b.allocated;
        for(auto &a:banks)for(auto &b:a.second.w)bytes+=b.allocated;
        return bytes;
    }
    size_t available(){
        size_t cap=std::min<size_t>(size_t(setting("EX9_CACHE_MIB",768,4096))<<20,mem.memoryHeaps[heap].size/4);
        if(budget){
            VkPhysicalDeviceMemoryBudgetPropertiesEXT stats{};
            stats.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 info{};
            info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;info.pNext=&stats;
            memory2(gpu,&info);
            size_t limit=stats.heapBudget[heap],used=stats.heapUsage[heap];
            size_t free=limit-std::min(used,limit),reserve=std::min<size_t>(limit/10,128u<<20);
            cap=std::min(cap,free>reserve?resident()+(free-reserve)/2:resident()/2);
        }
        return cap;
    }
    void evict(u32 id){
        auto &a=banks.at(id);
        for(auto &b:a.w)clear(b);
        banks.erase(id);
        if(getenv("EX9_VK_TEST"))fprintf(stderr,"EX9 Vulkan evicted=%u\n",id);
    }
    bool make_room(size_t additional,size_t cap,u32 keep){
        while(resident()+additional>cap || banks.size()+!banks.count(keep)>size_t(setting("EX9_CACHE_LAYERS",8,128))){
            auto victim=banks.end();
            for(auto i=banks.begin();i!=banks.end();++i)
                if(i->first!=keep && (victim==banks.end()||i->second.tick<victim->second.tick))victim=i;
            if(victim==banks.end())return false;
            evict(victim->first);
        }
        return true;
    }
    u32 type(u32 mask){
        unsigned flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for(u32 i=0;i<mem.memoryTypeCount;i++)
            if((mask&(1u<<i))&&mem.memoryTypes[i].heapIndex==heap&&(mem.memoryTypes[i].propertyFlags&flags)==flags)return i;
        throw std::runtime_error("no coherent memory in budgeted heap");
    }
    bool attach(Buffer &b,const HostBytes &h){
        if(!hostprops||!h.ptr||!alignment||uintptr_t(h.data())%alignment||h.size()>maxRange)return false;
        if(b.owner && b.owner==h.ptr)return true;
        clear(b);
        try{
            constexpr auto flag=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkExternalMemoryBufferCreateInfo ext{};ext.sType=VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext.handleTypes=flag;
            VkBufferCreateInfo info{};info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            info.pNext=&ext;info.size=h.size();info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            ok(CreateBuffer(dev,&info,nullptr,&b.buf));
            VkMemoryRequirements req{};GetBufferMemoryRequirements(dev,b.buf,&req);
            VkMemoryHostPointerPropertiesEXT props{};props.sType=VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            ok(hostprops(dev,flag,h.data(),&props));
            VkImportMemoryHostPointerInfoEXT imp{};imp.sType=VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            imp.handleType=flag;imp.pHostPointer=h.data();
            VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;a.pNext=&imp;
            a.memoryTypeIndex=type(props.memoryTypeBits&req.memoryTypeBits);
            a.allocationSize=((req.size+alignment-1)/alignment)*alignment;
            require(a.allocationSize<=h.allocated);
            ok(AllocateMemory(dev,&a,nullptr,&b.mem));ok(BindBufferMemory(dev,b.buf,b.mem,0));
            b.owner=h.ptr;b.allocated=a.allocationSize;b.len=h.size();return true;
        }catch(...){clear(b);return false;}
    }
    static void ok(VkResult r){require(r==VK_SUCCESS);}
    void clear(Buffer &b){
        if(b.p)UnmapMemory(dev,b.mem);
        if(b.buf)DestroyBuffer(dev,b.buf,nullptr);
        if(b.mem)FreeMemory(dev,b.mem,nullptr);
        b=Buffer{};
    }
    void ensure(Buffer &b,size_t n){
        if(!b.owner && b.len>=n)return;
        require(n&&n<=maxRange);
        clear(b);
        VkBufferCreateInfo info{};info.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size=n;info.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ok(CreateBuffer(dev,&info,nullptr,&b.buf));
        VkMemoryRequirements req;GetBufferMemoryRequirements(dev,b.buf,&req);
        VkMemoryAllocateInfo a{};a.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        a.allocationSize=req.size;
        a.memoryTypeIndex=type(req.memoryTypeBits);b.allocated=req.size;
        ok(AllocateMemory(dev,&a,nullptr,&b.mem));ok(BindBufferMemory(dev,b.buf,b.mem,0));
        ok(MapMemory(dev,b.mem,0,n,0,&b.p));b.len=n;
    }
public:
    bool pending=false,cold=true;
    bool complete(){
        auto r=WaitForFences(dev,1,&fence,VK_TRUE,0);
        return r==VK_SUCCESS||r==VK_ERROR_DEVICE_LOST;
    }
    ~Vulkan(){
        if(dev){
            if(fence)DestroyFence(dev,fence,nullptr);
            if(cmds)DestroyCommandPool(dev,cmds,nullptr);
            if(pool)DestroyDescriptorPool(dev,pool,nullptr);
            if(pipeline)DestroyPipeline(dev,pipeline,nullptr);
            if(shader)DestroyShaderModule(dev,shader,nullptr);
            if(pl)DestroyPipelineLayout(dev,pl,nullptr);
            if(layout)DestroyDescriptorSetLayout(dev,layout,nullptr);
            while(!banks.empty())evict(banks.begin()->first);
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

        for(auto g:devices){
            VkPhysicalDeviceProperties props;GetPhysicalDeviceProperties(g,&props);
            if(props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !getenv("EX9_VK_TEST"))continue;
            fprintf(stderr,"EX9 Vulkan device=%s\n",props.deviceName);
            maxRange=props.limits.maxStorageBufferRange;gpu=g;break;
        }
        require(gpu!=nullptr);
        VkPhysicalDeviceProperties props;GetPhysicalDeviceProperties(gpu,&props);
        auto prop2=reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(SYM("vkGetPhysicalDeviceProperties2"));
        memory2=reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(SYM("vkGetPhysicalDeviceMemoryProperties2"));
        auto external=reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(SYM("vkGetPhysicalDeviceExternalBufferProperties"));
#undef SYM
        if(prop2 && app.apiVersion>=VK_API_VERSION_1_1 && props.apiVersion>=VK_API_VERSION_1_1 && !getenv("EX9_VK_PORTABLE")){
            VkPhysicalDeviceSubgroupProperties sg{};sg.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 info{};info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;info.pNext=&sg;
            prop2(gpu,&info);
            subgroup=(sg.supportedStages&VK_SHADER_STAGE_COMPUTE_BIT)&&(sg.supportedOperations&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        }
        fprintf(stderr,"EX9 Vulkan subgroup=%d fused=1\n",int(subgroup));
        GetPhysicalDeviceMemoryProperties(gpu,&mem);
        unsigned coherent=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        u32 i=0;for(;i<mem.memoryTypeCount;i++)if((mem.memoryTypes[i].propertyFlags&coherent)==coherent)break;
        require(i<mem.memoryTypeCount);heap=mem.memoryTypes[i].heapIndex;
        const char *names[2];u32 enabled=0;
        if(app.apiVersion>=VK_API_VERSION_1_1 && props.apiVersion>=VK_API_VERSION_1_1){
            ok(EnumerateDeviceExtensionProperties(gpu,nullptr,&count,nullptr));
            std::vector<VkExtensionProperties> ex(count);
            ok(EnumerateDeviceExtensionProperties(gpu,nullptr,&count,ex.data()));
            for(auto &e:ex){
                if(memory2 && !strcmp(e.extensionName,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)){
                    budget=true;names[enabled++]=VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
                }
                if(prop2 && external && !getenv("EX9_NO_IMPORT") && !strcmp(e.extensionName,VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)){
                    VkPhysicalDeviceExternalBufferInfo q{};q.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
                    q.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;q.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
                    VkExternalBufferProperties res{};res.sType=VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
                    external(gpu,&q,&res);
                    auto flags=res.externalMemoryProperties.externalMemoryFeatures;
                    if((flags&VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)&&!(flags&VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)){
                        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};
                        hp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
                        VkPhysicalDeviceProperties2 pp{};pp.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                        pp.pNext=&hp;prop2(gpu,&pp);alignment=hp.minImportedHostPointerAlignment;
                        names[enabled++]=VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
                    }
                }
            }
        }
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        GetPhysicalDeviceQueueFamilyProperties(gpu,&count,families.data());
        u32 f=0;for(;f<count;f++)if(families[f].queueFlags&VK_QUEUE_COMPUTE_BIT)break;
        require(f<count);float priority=1;
        VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueCount=1;qi.queueFamilyIndex=f;qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
        di.enabledExtensionCount=enabled;di.ppEnabledExtensionNames=names;
        ok(CreateDevice(gpu,&di,nullptr,&dev));GetDeviceQueue(dev,f,0,&queue);
        if(alignment)hostprops=reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(GetDeviceProcAddr(dev,"vkGetMemoryHostPointerPropertiesEXT"));
        fprintf(stderr,"EX9 Vulkan budget_ext=%d host_import=%d\n",int(budget),int(hostprops!=nullptr));
        VkDescriptorSetLayoutBinding bindings[8]{};
        for(u32 i=0;i<8;i++)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{};li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=8;li.pBindings=bindings;
        ok(CreateDescriptorSetLayout(dev,&li,nullptr,&layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,52};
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
    const float *run(const Layer &l,const Batch &b,bool split){
        const auto &r=l.r;
        const u32 n=u32(b.jobs.size());
        const u32 layer=r.layer;
        const size_t cap=available(),row=span(r,0)+span(r,1)+span(r,2);
        size_t needs[]={0,0,0,b.x.size(),(n+b.n)*16,size_t(n)*(r.ff/256)*260,size_t(n+b.n)*r.dim*4,split?size_t(n)*r.ff*8:4};
        size_t temp=0;
        for(int i=3;i<8;i++){
            if(buffers[i].allocated>2*needs[i]+65536)clear(buffers[i]);
            temp+=std::max(needs[i],buffers[i].allocated);
        }
        if(temp>=cap){while(!banks.empty())evict(banks.begin()->first);for(auto &v:buffers)clear(v);return nullptr;}
        size_t capacity=std::min<size_t>(r.count,(cap-temp)/row);
        for(int m=0;m<3;m++)capacity=std::min(capacity,std::min<size_t>(maxRange,256u<<20)/span(r,m));
        if(getenv("EX9_VK_TEST")&&getenv("EX9_TEST_SLOTS"))capacity=std::min(capacity,size_t(setting("EX9_TEST_SLOTS",8,512)));
        if(banks.count(layer)){
            auto &old=banks.at(layer);
            if(!l.generation||old.generation!=l.generation||old.capacity>capacity)evict(layer);
        }
        std::array<bool,512> used{};
        size_t missing=0,distinct=0;
        for(auto &j:b.jobs)if(!used.at(j.expert)){used[j.expert]=true;distinct++;}
        if(banks.count(layer)&&banks.at(layer).capacity<distinct)evict(layer);
        size_t extra=temp;
        for(auto &v:buffers)extra-=v.allocated;
        if(!make_room(extra,cap,layer)||distinct>capacity){
            if(banks.count(layer))evict(layer);
            return nullptr;
        }
        if(!banks.count(layer)){
            if(!make_room(extra+capacity*row,cap,layer))return nullptr;
            auto &a=banks[layer];a.generation=l.generation;a.capacity=capacity;a.ids.fill(-1);
            a.direct=capacity==r.count;
            bool paired=l.w[0].stride==2*span(r,0)&&l.w[1].data==l.w[0].data+span(r,0);
            for(int m=0;m<3&&a.direct;m++){
                a.step[m]=u32(l.w[m].stride);
                if(m==1&&paired){a.offset[1]=a.offset[0]+u32(span(r,0));a.paired=true;continue;}
                auto h=l.host[m];
                if(!h.ptr)h=alias(l.w[m].data,capacity*l.w[m].stride,a.offset[m]);
                a.direct=attach(a.w[m],h);
            }
            if(!a.direct){
                a.paired=false;
                for(int m=0;m<3;m++){
                    a.offset[m]=0;a.step[m]=u32(span(r,m));ensure(a.w[m],capacity*span(r,m));
                }
            }
            else {for(u32 j=0;j<r.count;j++)a.ids.at(j)=int(j);a.slots=r.count;}
        }
        auto &bank=banks.at(layer);bank.tick=++tick;
        auto &ids=bank.ids;auto &slots=bank.slots;
        for(size_t j=0;j<used.size();j++)if(used[j]&&ids[j]<0)missing++;
        if(!attach(buffers[3],b.x)){
            ensure(buffers[3],b.x.size());memcpy(buffers[3].p,b.x.data(),b.x.size());
        }
        for(int i=4;i<8;i++)ensure(buffers[i],needs[i]);
        if(!make_room(0,cap,layer)){evict(layer);return nullptr;}
        if(getenv("EX9_VK_TEST"))fprintf(stderr,"EX9 Vulkan banks=%zu resident=%zu budget=%zu direct_w=%d direct_x=%d split=%d\n",
            banks.size(),resident(),cap,int(bank.direct),int(bool(buffers[3].owner)),int(split));
        std::vector<int> recycled;
        while(slots+missing>bank.capacity+recycled.size()){
            int victim=-1;
            for(u32 j=0;j<r.count;j++)if(ids[j]>=0&&!used[j]&&(victim<0||bank.touched[j]<bank.touched[victim]))victim=int(j);
            require(victim>=0);
            recycled.push_back(ids[victim]);ids[victim]=-1;
        }
        std::vector<std::array<u32,4>> jobs;
        jobs.reserve(n);
        size_t copied=0;
        for(u32 k=0;k<n;k++){
            const auto &j=b.jobs[k];
            auto &slot=ids.at(j.expert);
            if(slot<0){
                if(recycled.empty())slot=int(slots++);
                else{slot=recycled.back();recycled.pop_back();}
                std::lock_guard<std::mutex> hold(l.lease->lock);
                require(!l.lease->cancelled);
                for(int m=0;m<3;m++){
                    auto len=span(r,m);
                    memcpy((Byte*)bank.w[m].p+len*slot,l.w[m].data+j.expert*l.w[m].stride,len);
                    copied+=len;
                }
            }
            bank.touched[j.expert]=tick;
            u32 score;memcpy(&score,&j.score,4);
            jobs.push_back({j.token,u32(slot),k,score});
        }
        // Group routes by expert for locality, restore original order in the shader.
        std::sort(jobs.begin(),jobs.end(),[](auto &a,auto &b){return a[1]<b[1];});
        u32 end=0;
        for(u32 t=0;t<b.n;t++){
            u32 first=end;
            while(end<n&&b.jobs[end].token==t)++end;
            jobs.push_back({first,end,0,0});
        }
        require(end==n);
        memcpy(buffers[4].p,jobs.data(),jobs.size()*16);
        if(getenv("EX9_VK_TEST"))fprintf(stderr,"EX9 Vulkan layer=%u copied_bytes=%zu slots=%u\n",layer,copied,slots);
        ok(ResetCommandPool(dev,cmds,0));
        for(u32 i=0;i<8;i++){
            auto &buf=i<3?bank.w[i==1&&bank.paired?0:i]:buffers[i];
            VkDescriptorBufferInfo info{buf.buf,0,buf.len};
            VkWriteDescriptorSet wr{};wr.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr.dstSet=sets[0];wr.dstBinding=i;wr.descriptorCount=1;
            wr.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr.pBufferInfo=&info;
            UpdateDescriptorSets(dev,1,&wr,0,nullptr);
        }
        VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        ok(BeginCommandBuffer(cmd,&begin));CmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        CmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,sets,0,nullptr);
        u32 params[]={r.dim,r.ff,r.bits[0],r.bits[1],r.bits[2],0,bank.offset[0],bank.offset[1],bank.offset[2],bank.step[0],bank.step[1],bank.step[2],n};
        VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        if(split){
            for(u32 stage:{2u,3u}){
                params[5]=stage;CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
                CmdDispatch(cmd,r.ff/64,n,1);
            }
            CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
            params[5]=4;
        }
        CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
        CmdDispatch(cmd,r.ff/256,n,1);
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        params[5]=1;
        CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
        CmdDispatch(cmd,r.dim/64,n,1);
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        params[5]=5;
        CmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof params,params);
        CmdDispatch(cmd,r.dim/64,b.n,1);
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        CmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        ok(EndCommandBuffer(cmd));
        VkSubmitInfo sub{};sub.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;sub.commandBufferCount=1;sub.pCommandBuffers=&cmd;
        ok(ResetFences(dev,1,&fence));ok(QueueSubmit(queue,1,&sub,fence));
        pending=true;
        const auto ms=setting("EX9_VK_TIMEOUT_MS",cold?20000:5000,30000);
        auto status=WaitForFences(dev,1,&fence,VK_TRUE,uint64_t(ms)*1000000);
        if(status!=VK_SUCCESS)fprintf(stderr,"EX9 Vulkan fence status=%d limit_ms=%d quarantined\n",int(status),ms);
        ok(status);pending=false;cold=false;
        return (const float*)buffers[6].p;
    }
};
#undef EXVK
struct Decision {uint64_t generation=0;int selected=0;
    int prior=0;
    int count[2]{};
    double ratios[2][3]{};
    bool bad[2]{};
    int next()const{
        if(prior==2 && !bad[1] && count[0]==count[1])return 2;
        if(bad[0])return 2;
        if(bad[1])return 1;
        return count[0]<=count[1]?1:2;
    }
    void observe(int mode,bool valid,double ratio){
        int i=mode-1;
        if(!valid)bad[i]=true;
        else if(count[i]<4){
            int n=count[i]++;
            if(n)ratios[i][n-1]=ratio;
        }
        if((bad[0]||count[0]>=4)&&(bad[1]||count[1]>=4)){
            selected=-1;double best=1;
            for(int j=0;j<2;j++)if(!bad[j]){
                auto &v=ratios[j];std::sort(v,v+3);
                if(v[1]<best){selected=j+1;best=v[1];}
            }
        }
    }
};
inline std::array<Decision,128> &decisions(){static std::array<Decision,128> a{};return a;}
inline bool &gpu_disabled(){static bool b=false;return b;}
inline bool cpu_only(const Layer &l){
    auto mode=getenv("EX9_GPU");
    auto &a=decisions().at(l.r.layer);
    return !mode || (strcmp(mode,"on")&&strcmp(mode,"auto")) || gpu_disabled() ||
           (a.generation==l.generation && a.selected<0);
}
}
