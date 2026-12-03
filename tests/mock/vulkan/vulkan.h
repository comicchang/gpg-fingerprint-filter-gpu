// Minimal Vulkan 1.1 API surface used by vulkan_runner.cpp, so the backend can be compiled and
// linked with -Wall -Wextra -Werror on machines without the Vulkan SDK (`make vulkan-mock`).
// It is NOT a usable implementation: every entry point fails or does nothing.

#ifndef GPG_MOCK_VULKAN_H_
#define GPG_MOCK_VULKAN_H_

#include <cstddef>
#include <cstdint>

typedef uint32_t VkBool32;
typedef uint32_t VkFlags;
typedef VkFlags VkMemoryPropertyFlags;
typedef VkFlags VkBufferUsageFlags;
typedef VkFlags VkQueueFlags;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;
typedef struct VkBuffer_T *VkBuffer;
typedef struct VkDeviceMemory_T *VkDeviceMemory;
typedef struct VkDescriptorSetLayout_T *VkDescriptorSetLayout;
typedef struct VkPipelineLayout_T *VkPipelineLayout;
typedef struct VkDescriptorPool_T *VkDescriptorPool;
typedef struct VkDescriptorSet_T *VkDescriptorSet;
typedef struct VkCommandPool_T *VkCommandPool;
typedef struct VkFence_T *VkFence;
typedef struct VkShaderModule_T *VkShaderModule;
typedef struct VkPipeline_T *VkPipeline;
typedef struct VkBufferView_T *VkBufferView;

typedef int32_t VkResult;
#define VK_SUCCESS 0
#define VK_ERROR_INITIALIZATION_FAILED (-3)
#define VK_NULL_HANDLE nullptr
#define VK_TRUE 1u
#define VK_WHOLE_SIZE (~0ULL)
#define VK_API_VERSION_1_1 ((1u << 22) | (1u << 12))
#define VK_VERSION_MAJOR(v) ((v) >> 22)
#define VK_VERSION_MINOR(v) (((v) >> 12) & 0x3ffu)

#define VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME "VK_KHR_portability_enumeration"
#define VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME "VK_KHR_portability_subset"
#define VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR 0x00000001u

typedef enum VkStructureType {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 19,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
} VkStructureType;

typedef enum VkPhysicalDeviceType {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
} VkPhysicalDeviceType;

typedef enum VkDescriptorType {
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
} VkDescriptorType;

typedef enum VkShaderStageFlagBits {
    VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u,
} VkShaderStageFlagBits;
#define VK_SHADER_STAGE_COMPUTE_BIT VK_SHADER_STAGE_COMPUTE_BIT

#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u

typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkExtensionProperties {
    char extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct VkPhysicalDeviceLimits {
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    VkPhysicalDeviceType deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    VkPhysicalDeviceLimits limits;
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceSubgroupProperties {
    VkStructureType sType;
    void *pNext;
    uint32_t subgroupSize;
    VkFlags supportedStages;
    VkFlags supportedOperations;
    VkBool32 quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct VkPhysicalDeviceProperties2 {
    VkStructureType sType;
    void *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

#define VK_SUBGROUP_FEATURE_BASIC_BIT 0x00000001u
#define VK_SUBGROUP_FEATURE_VOTE_BIT 0x00000002u

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    VkDescriptorType descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct VkPipelineLayoutCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct VkDescriptorPoolCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct VkDescriptorSetAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct VkWriteDescriptorSet {
    VkStructureType sType;
    const void *pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    VkDescriptorType descriptorType;
    const struct VkDescriptorImageInfo *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const VkBufferView *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkCommandPool commandPool;
    int level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkFenceCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    int sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    struct {
        VkDeviceSize size;
        VkFlags flags;
    } memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkSpecializationMapEntry {
    uint32_t constantID;
    uint32_t offset;
    size_t size;
} VkSpecializationMapEntry;

typedef struct VkSpecializationInfo {
    uint32_t mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    size_t dataSize;
    const void *pData;
} VkSpecializationInfo;

typedef struct VkPipelineShaderStageCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char *pName;
    const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct VkComputePipelineCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct VkSubmitInfo {
    VkStructureType sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const void *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void *pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkShaderModuleCreateInfo {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

// ---- Entry points (all fail or no-op) -------------------------------------------------------

static inline VkResult vkCreateInstance(const VkInstanceCreateInfo *, const void *, VkInstance *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyInstance(VkInstance, const void *) {}
static inline VkResult vkEnumerateInstanceExtensionProperties(const char *, uint32_t *count,
                                                              VkExtensionProperties *) {
    if (count) *count = 0;
    return VK_SUCCESS;
}
static inline VkResult vkEnumeratePhysicalDevices(VkInstance, uint32_t *count, VkPhysicalDevice *) {
    if (count) *count = 0;
    return VK_SUCCESS;
}
static inline VkResult vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char *,
                                                           uint32_t *count,
                                                           VkExtensionProperties *) {
    if (count) *count = 0;
    return VK_SUCCESS;
}
static inline void vkGetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties *p) {
    if (p) *p = VkPhysicalDeviceProperties{};
}
static inline void vkGetPhysicalDeviceProperties2(VkPhysicalDevice,
                                                  VkPhysicalDeviceProperties2 *p) {
    if (!p) return;
    *p = VkPhysicalDeviceProperties2{};
    if (p->pNext) {
        auto *sub = static_cast<VkPhysicalDeviceSubgroupProperties *>(p->pNext);
        sub->subgroupSize = 0;
        sub->supportedOperations = 0;
    }
}
static inline void vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t *count,
                                                            VkQueueFamilyProperties *) {
    if (count) *count = 0;
}
static inline void vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice,
                                                       VkPhysicalDeviceMemoryProperties *p) {
    if (p) *p = VkPhysicalDeviceMemoryProperties{};
}
static inline VkResult vkCreateDevice(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *,
                                      VkDevice *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyDevice(VkDevice, const void *) {}
static inline void vkGetDeviceQueue(VkDevice, uint32_t, uint32_t, VkQueue *p) {
    if (p) *p = VK_NULL_HANDLE;
}
static inline VkResult vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo *,
                                                   const void *, VkDescriptorSetLayout *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const void *) {}
static inline VkResult vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo *,
                                              const void *, VkPipelineLayout *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyPipelineLayout(VkDevice, VkPipelineLayout, const void *) {}
static inline VkResult vkCreateDescriptorPool(VkDevice, const VkDescriptorPoolCreateInfo *,
                                              const void *, VkDescriptorPool *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyDescriptorPool(VkDevice, VkDescriptorPool, const void *) {}
static inline VkResult vkCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo *, const void *,
                                           VkCommandPool *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyCommandPool(VkDevice, VkCommandPool, const void *) {}
static inline VkResult vkAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo *,
                                                VkCommandBuffer *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline VkResult vkCreateFence(VkDevice, const VkFenceCreateInfo *, const void *,
                                     VkFence *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyFence(VkDevice, VkFence, const void *) {}
static inline VkResult vkCreateBuffer(VkDevice, const VkBufferCreateInfo *, const void *,
                                      VkBuffer *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyBuffer(VkDevice, VkBuffer, const void *) {}
static inline void vkGetBufferMemoryRequirements(VkDevice, VkBuffer, VkMemoryRequirements *p) {
    if (p) *p = VkMemoryRequirements{};
}
static inline VkResult vkAllocateMemory(VkDevice, const VkMemoryAllocateInfo *, const void *,
                                        VkDeviceMemory *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkFreeMemory(VkDevice, VkDeviceMemory, const void *) {}
static inline VkResult vkBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) {
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline VkResult vkMapMemory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags,
                                   void **p) {
    if (p) *p = nullptr;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkUnmapMemory(VkDevice, VkDeviceMemory) {}
static inline VkResult vkAllocateDescriptorSets(VkDevice, const VkDescriptorSetAllocateInfo *,
                                                VkDescriptorSet *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkUpdateDescriptorSets(VkDevice, uint32_t, const VkWriteDescriptorSet *,
                                          uint32_t, const void *) {}
static inline VkResult vkDeviceWaitIdle(VkDevice) { return VK_SUCCESS; }
static inline VkResult vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo *,
                                            const void *, VkShaderModule *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyShaderModule(VkDevice, VkShaderModule, const void *) {}
static inline VkResult vkCreateComputePipelines(VkDevice, VkPipeline, uint32_t,
                                                const VkComputePipelineCreateInfo *, const void *,
                                                VkPipeline *p) {
    if (p) *p = VK_NULL_HANDLE;
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkDestroyPipeline(VkDevice, VkPipeline, const void *) {}
static inline VkResult vkResetCommandBuffer(VkCommandBuffer, VkFlags) { return VK_SUCCESS; }
static inline VkResult vkBeginCommandBuffer(VkCommandBuffer, const VkCommandBufferBeginInfo *) {
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline void vkCmdBindPipeline(VkCommandBuffer, int, VkPipeline) {}
static inline void vkCmdBindDescriptorSets(VkCommandBuffer, int, VkPipelineLayout, uint32_t,
                                           uint32_t, const VkDescriptorSet *, uint32_t,
                                           const uint32_t *) {}
static inline void vkCmdPushConstants(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t,
                                      uint32_t, const void *) {}
static inline void vkCmdDispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t) {}
static inline VkResult vkEndCommandBuffer(VkCommandBuffer) { return VK_SUCCESS; }
static inline VkResult vkResetFences(VkDevice, uint32_t, const VkFence *) { return VK_SUCCESS; }
static inline VkResult vkQueueSubmit(VkQueue, uint32_t, const VkSubmitInfo *, VkFence) {
    return VK_ERROR_INITIALIZATION_FAILED;
}
static inline VkResult vkWaitForFences(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t) {
    return VK_ERROR_INITIALIZATION_FAILED;
}

#endif // GPG_MOCK_VULKAN_H_
