#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
#include <stdio.h>
#include <windows.h>
#define GET(f) PFN_vk##f f=(PFN_vk##f)GetProcAddress(lib,"vk"#f); if(!f)return 3
int main(void){
    HMODULE lib=LoadLibraryExW(L"vulkan-1.dll",NULL,0x800);
    if(!lib)return 2;
    GET(CreateInstance); GET(EnumeratePhysicalDevices); GET(GetPhysicalDeviceProperties);
    GET(GetPhysicalDeviceQueueFamilyProperties); GET(CreateDevice); GET(DestroyDevice); GET(DestroyInstance);
    VkInstanceCreateInfo ci={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkInstance inst;
    if(CreateInstance(&ci,NULL,&inst)!=VK_SUCCESS)return 4;
    VkPhysicalDevice list[32];
    uint32_t n=32;
    int rc=5;
    if(EnumeratePhysicalDevices(inst,&n,list)==VK_SUCCESS){
        for(uint32_t i=0;i<n;i++){
            VkPhysicalDeviceProperties props;
            GetPhysicalDeviceProperties(list[i],&props);
            if(props.vendorID!=0x1002 || props.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)continue;
            VkQueueFamilyProperties queues[64];
            uint32_t count=64;
            GetPhysicalDeviceQueueFamilyProperties(list[i],&count,queues);
            for(uint32_t j=0;j<count;j++){
                if(!(queues[j].queueFlags & VK_QUEUE_COMPUTE_BIT))continue;
                float priority=1.0f;
                VkDeviceQueueCreateInfo q={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                    .queueFamilyIndex=j,.queueCount=1,.pQueuePriorities=&priority};
                VkDeviceCreateInfo dc={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                    .queueCreateInfoCount=1,.pQueueCreateInfos=&q};
                VkDevice dev;
                if(CreateDevice(list[i],&dc,NULL,&dev)==VK_SUCCESS){
                    printf("Vulkan compute OK: %s\n",props.deviceName);
                    DestroyDevice(dev,NULL);
                    rc=0;
                    break;
                }
            }
            if(!rc)break;
        }
    }
    DestroyInstance(inst,NULL);
    return rc;
}
