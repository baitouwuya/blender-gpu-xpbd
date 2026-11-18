// SPDX-License-Identifier: GPL-2.0-or-later
// Zero-SDK-Dependency Cross-Platform Dynamic Vulkan 1.1 Compute Loader & Arena Allocator
// Supports Windows (vulkan-1.dll), Linux (libvulkan.so.1), and macOS (MoltenVK portability).

#pragma once

#include "platform_dl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <filesystem>
#endif
#include <mutex>
#include <string>
#include <vector>

static_assert(sizeof(void*) == 8, "64-bit target required for Vulkan non-dispatchable handles");

// ---------------------------------------------------------------------------
// Minimal Standard Khronos Vulkan 1.1 C ABI Types & Constants
// ---------------------------------------------------------------------------
using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkSampleCountFlags = VkFlags;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;

using VkDeviceMemory = uint64_t;
using VkBuffer = uint64_t;
using VkFence = uint64_t;
using VkShaderModule = uint64_t;
using VkPipelineCache = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;

constexpr uint64_t VK_NULL_H = 0ULL;
constexpr uint32_t VK_TRUE_V = 1U;
constexpr uint32_t VK_FALSE_V = 0U;
constexpr uint64_t VK_WHOLE_SIZE_V = ~0ULL;
constexpr uint32_t VK_QUEUE_FAMILY_IGNORED_V = ~0U;
constexpr size_t VK_MAX_PHYSICAL_DEVICE_NAME_SIZE_V = 256;
constexpr size_t VK_UUID_SIZE_V = 16;
constexpr size_t VK_MAX_EXTENSION_NAME_SIZE_V = 256;
constexpr size_t VK_MAX_MEMORY_TYPES_V = 32;
constexpr size_t VK_MAX_MEMORY_HEAPS_V = 16;

constexpr uint32_t VK_MAKE_API_VER(uint32_t variant, uint32_t major, uint32_t minor, uint32_t patch) {
    return (variant << 29) | (major << 22) | (minor << 12) | patch;
}
constexpr uint32_t VK_VER_MAJOR(uint32_t v) { return (v >> 22) & 0x7FU; }
constexpr uint32_t VK_VER_MINOR(uint32_t v) { return (v >> 12) & 0x3FFU; }

constexpr int32_t VK_SUCCESS_V = 0;

// VkStructureType
constexpr int32_t VK_STYPE_APPLICATION_INFO = 0;
constexpr int32_t VK_STYPE_INSTANCE_CREATE_INFO = 1;
constexpr int32_t VK_STYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr int32_t VK_STYPE_DEVICE_CREATE_INFO = 3;
constexpr int32_t VK_STYPE_SUBMIT_INFO = 4;
constexpr int32_t VK_STYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr int32_t VK_STYPE_FENCE_CREATE_INFO = 8;
constexpr int32_t VK_STYPE_BUFFER_CREATE_INFO = 12;
constexpr int32_t VK_STYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr int32_t VK_STYPE_PIPELINE_CACHE_CREATE_INFO = 17;
constexpr int32_t VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr int32_t VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr int32_t VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr int32_t VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr int32_t VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr int32_t VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr int32_t VK_STYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr int32_t VK_STYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr int32_t VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr int32_t VK_STYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr int32_t VK_STYPE_MEMORY_BARRIER = 46;

// Flags & Enums
constexpr uint32_t VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR_V = 0x00000001U;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU_V = 1;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU_V = 2;
constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU_V = 3;

constexpr uint32_t VK_QUEUE_GRAPHICS_BIT_V = 0x00000001U;
constexpr uint32_t VK_QUEUE_COMPUTE_BIT_V = 0x00000002U;
constexpr uint32_t VK_MEMORY_HEAP_DEVICE_LOCAL_BIT_V = 0x00000001U;

constexpr uint32_t VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT_V = 0x00000001U;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT_V = 0x00000002U;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_COHERENT_BIT_V = 0x00000004U;
constexpr uint32_t VK_MEMORY_PROPERTY_HOST_CACHED_BIT_V = 0x00000008U;

constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_SRC_BIT_V = 0x00000001U;
constexpr uint32_t VK_BUFFER_USAGE_TRANSFER_DST_BIT_V = 0x00000002U;
constexpr uint32_t VK_BUFFER_USAGE_STORAGE_BUFFER_BIT_V = 0x00000020U;

constexpr uint32_t VK_SHADER_STAGE_COMPUTE_BIT_V = 0x00000020U;
constexpr int32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V = 7;
constexpr int32_t VK_PIPELINE_BIND_POINT_COMPUTE_V = 1;

constexpr uint32_t VK_COMMAND_POOL_CREATE_TRANSIENT_BIT_V = 0x00000001U;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT_V = 0x00000002U;
constexpr uint32_t VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT_V = 0x00000001U;

constexpr uint32_t VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT_V = 0x00000800U;
constexpr uint32_t VK_PIPELINE_STAGE_TRANSFER_BIT_V = 0x00001000U;
constexpr uint32_t VK_PIPELINE_STAGE_HOST_BIT_V = 0x00004000U;

constexpr uint32_t VK_ACCESS_SHADER_READ_BIT_V = 0x00000020U;
constexpr uint32_t VK_ACCESS_SHADER_WRITE_BIT_V = 0x00000040U;
constexpr uint32_t VK_ACCESS_TRANSFER_READ_BIT_V = 0x00000800U;
constexpr uint32_t VK_ACCESS_TRANSFER_WRITE_BIT_V = 0x00001000U;
constexpr uint32_t VK_ACCESS_HOST_READ_BIT_V = 0x00002000U;
constexpr uint32_t VK_ACCESS_HOST_WRITE_BIT_V = 0x00004000U;

struct VkApplicationInfo {
    int32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkExtensionProperties {
    char extensionName[VK_MAX_EXTENSION_NAME_SIZE_V];
    uint32_t specVersion;
};

struct VkExtent3D {
    uint32_t width, height, depth;
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};

struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES_V];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS_V];
};

struct VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D, maxImageDimension2D, maxImageDimension3D, maxImageDimensionCube;
    uint32_t maxImageArrayLayers, maxTexelBufferElements, maxUniformBufferRange, maxStorageBufferRange;
    uint32_t maxPushConstantsSize, maxMemoryAllocationCount, maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity, sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets, maxPerStageDescriptorSamplers, maxPerStageDescriptorUniformBuffers;
    uint32_t maxPerStageDescriptorStorageBuffers, maxPerStageDescriptorSampledImages, maxPerStageDescriptorStorageImages;
    uint32_t maxPerStageDescriptorInputAttachments, maxPerStageResources;
    uint32_t maxDescriptorSetSamplers, maxDescriptorSetUniformBuffers, maxDescriptorSetUniformBuffersDynamic;
    uint32_t maxDescriptorSetStorageBuffers, maxDescriptorSetStorageBuffersDynamic;
    uint32_t maxDescriptorSetSampledImages, maxDescriptorSetStorageImages, maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes, maxVertexInputBindings, maxVertexInputAttributeOffset, maxVertexInputBindingStride;
    uint32_t maxVertexOutputComponents, maxTessellationGenerationLevel, maxTessellationPatchSize;
    uint32_t maxTessellationControlPerVertexInputComponents, maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents, maxTessellationControlTotalOutputComponents;
    uint32_t maxTessellationEvaluationInputComponents, maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations, maxGeometryInputComponents, maxGeometryOutputComponents;
    uint32_t maxGeometryOutputVertices, maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents, maxFragmentOutputAttachments, maxFragmentDualSrcAttachments, maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits, subTexelPrecisionBits, mipmapPrecisionBits;
    uint32_t maxDrawIndexedIndexValue, maxDrawIndirectCount;
    float maxSamplerLodBias, maxSamplerAnisotropy;
    uint32_t maxViewports, maxViewportDimensions[2];
    float viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment, minUniformBufferOffsetAlignment, minStorageBufferOffsetAlignment;
    int32_t minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float minInterpolationOffset, maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth, maxFramebufferHeight, maxFramebufferLayers;
    VkSampleCountFlags framebufferColorSampleCounts, framebufferDepthSampleCounts, framebufferStencilSampleCounts, framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkSampleCountFlags sampledImageColorSampleCounts, sampledImageIntegerSampleCounts, sampledImageDepthSampleCounts, sampledImageStencilSampleCounts, storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    VkBool32 timestampComputeAndGraphics;
    float timestampPeriod;
    uint32_t maxClipDistances, maxCullDistances, maxCombinedClipAndCullDistances, discreteQueuePriorities;
    float pointSizeRange[2], lineWidthRange[2], pointSizeGranularity, lineWidthGranularity;
    VkBool32 strictLines, standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment, optimalBufferCopyRowPitchAlignment, nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE_V];
    uint8_t pipelineCacheUUID[VK_UUID_SIZE_V];
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
};
static_assert(sizeof(VkPhysicalDeviceProperties) == 824, "VkPhysicalDeviceProperties ABI mismatch");

struct VkDeviceQueueCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};

struct VkBufferCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    int32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    int32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkPipelineCacheCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t initialDataSize;
    const void* pInitialData;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    int32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
    int32_t type;
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    int32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    int32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    int32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    int32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    int32_t level; // 0 = PRIMARY
    uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};

struct VkMemoryBarrier {
    int32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct VkSubmitInfo {
    int32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const void* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const void* pSignalSemaphores;
};

struct VkFenceCreateInfo {
    int32_t sType;
    const void* pNext;
    VkFlags flags;
};

// ---------------------------------------------------------------------------
// Dynamic Vulkan Loader + Persistent Compute Device Singleton
// ---------------------------------------------------------------------------
using PFN_vkVoidFunction = void(VKAPI_PTR*)();

struct VulkanApiTable {
    DynLib lib;
    bool loaded = false;

    PFN_vkVoidFunction (VKAPI_PTR* vkGetInstanceProcAddr)(VkInstance, const char*) = nullptr;
    int32_t (VKAPI_PTR* vkEnumerateInstanceExtensionProperties)(const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;

    // Instance-level
    void (VKAPI_PTR* vkDestroyInstance)(VkInstance, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void (VKAPI_PTR* vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
    void (VKAPI_PTR* vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void (VKAPI_PTR* vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    int32_t (VKAPI_PTR* vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
    PFN_vkVoidFunction (VKAPI_PTR* vkGetDeviceProcAddr)(VkDevice, const char*) = nullptr;

    // Device-level
    void (VKAPI_PTR* vkDestroyDevice)(VkDevice, const void*) = nullptr;
    void (VKAPI_PTR* vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void (VKAPI_PTR* vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void (VKAPI_PTR* vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    int32_t (VKAPI_PTR* vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void (VKAPI_PTR* vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    int32_t (VKAPI_PTR* vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void (VKAPI_PTR* vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    int32_t (VKAPI_PTR* vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void (VKAPI_PTR* vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreatePipelineCache)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*) = nullptr;
    void (VKAPI_PTR* vkDestroyPipelineCache)(VkDevice, VkPipelineCache, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void (VKAPI_PTR* vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void (VKAPI_PTR* vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void (VKAPI_PTR* vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
    void (VKAPI_PTR* vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
    void (VKAPI_PTR* vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void (VKAPI_PTR* vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    int32_t (VKAPI_PTR* vkResetCommandBuffer)(VkCommandBuffer, VkFlags) = nullptr;
    int32_t (VKAPI_PTR* vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    int32_t (VKAPI_PTR* vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
    void (VKAPI_PTR* vkCmdBindPipeline)(VkCommandBuffer, int32_t, VkPipeline) = nullptr;
    void (VKAPI_PTR* vkCmdBindDescriptorSets)(VkCommandBuffer, int32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (VKAPI_PTR* vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void (VKAPI_PTR* vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (VKAPI_PTR* vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
    void (VKAPI_PTR* vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) = nullptr;
    void (VKAPI_PTR* vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void (VKAPI_PTR* vkDestroyFence)(VkDevice, VkFence, const void*) = nullptr;
    int32_t (VKAPI_PTR* vkResetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
    int32_t (VKAPI_PTR* vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    int32_t (VKAPI_PTR* vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
    int32_t (VKAPI_PTR* vkQueueWaitIdle)(VkQueue) = nullptr;
    int32_t (VKAPI_PTR* vkDeviceWaitIdle)(VkDevice) = nullptr;

    static void dladdr_anchor() {}

    bool load_library(std::string& err) {
        if (loaded) return true;
#if defined(_WIN32)
        bool ok = lib.open_any({"vulkan-1.dll"});
#elif defined(__APPLE__)
        // macOS direct MoltenVK & Vulkan Loader discovery:
        // 1. Sibling libMoltenVK.dylib bundled alongside libgpu_xpbd.dylib (zero external SDK needed)
        // 2. VULKAN_SDK / ~/VulkanSDK/<ver>/macOS/lib
        // 3. Homebrew (/opt/homebrew/lib) & /usr/local/lib
        std::vector<std::string> candidates;
        Dl_info dl_info{};
        if (dladdr(reinterpret_cast<const void*>(&VulkanApiTable::dladdr_anchor), &dl_info) != 0 && dl_info.dli_fname) {
            std::error_code ec;
            std::filesystem::path self_dir = std::filesystem::path(dl_info.dli_fname).parent_path();
            if (!self_dir.empty()) {
                candidates.push_back((self_dir / "libMoltenVK.dylib").string());
                candidates.push_back((self_dir / "libvulkan.1.dylib").string());
            }
        }
        candidates.push_back("@loader_path/libMoltenVK.dylib");
        candidates.push_back("@rpath/libMoltenVK.dylib");
        if (const char* vk_sdk = std::getenv("VULKAN_SDK"); vk_sdk && vk_sdk[0]) {
            std::filesystem::path sdk_lib = std::filesystem::path(vk_sdk) / "lib";
            candidates.push_back((sdk_lib / "libMoltenVK.dylib").string());
            candidates.push_back((sdk_lib / "libvulkan.1.dylib").string());
        }
        if (const char* home = std::getenv("HOME"); home && home[0]) {
            std::error_code ec;
            std::filesystem::path sdk_base = std::filesystem::path(home) / "VulkanSDK";
            if (std::filesystem::is_directory(sdk_base, ec)) {
                std::vector<std::filesystem::path> vers;
                for (const auto& entry : std::filesystem::directory_iterator(sdk_base, ec)) {
                    if (entry.is_directory(ec)) vers.push_back(entry.path());
                }
                std::sort(vers.begin(), vers.end(), std::greater<std::filesystem::path>());
                for (const auto& vdir : vers) {
                    std::filesystem::path mlib = vdir / "macOS" / "lib";
                    candidates.push_back((mlib / "libMoltenVK.dylib").string());
                    candidates.push_back((mlib / "libvulkan.1.dylib").string());
                }
            }
        }
        for (const char* sys_path : {
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "libMoltenVK.dylib",
            "libvulkan.1.dylib",
        }) {
            candidates.emplace_back(sys_path);
        }
        bool ok = false;
        for (const std::string& cand : candidates) {
            if (lib.open(cand.c_str())) {
                ok = true;
                break;
            }
        }
#else
        bool ok = lib.open_any({"libvulkan.so.1", "libvulkan.so"});
#endif
        if (!ok) {
            err = "Failed to load Vulkan runtime library (vulkan-1 / libvulkan / MoltenVK not found)";
            return false;
        }
        vkGetInstanceProcAddr = reinterpret_cast<decltype(vkGetInstanceProcAddr)>(lib.sym("vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr) {
            err = "vkGetInstanceProcAddr missing in Vulkan library";
            return false;
        }
        vkEnumerateInstanceExtensionProperties = reinterpret_cast<decltype(vkEnumerateInstanceExtensionProperties)>(
            vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceExtensionProperties")
        );
        vkCreateInstance = reinterpret_cast<decltype(vkCreateInstance)>(
            vkGetInstanceProcAddr(nullptr, "vkCreateInstance")
        );
        if (!vkCreateInstance) {
            err = "vkCreateInstance missing in Vulkan loader";
            return false;
        }
        loaded = true;
        return true;
    }

    bool load_instance_procs(VkInstance inst, std::string& err) {
        auto sym = [&](auto& fn, const char* name) -> bool {
            PFN_vkVoidFunction p = vkGetInstanceProcAddr(inst, name);
            if (!p) {
                err = std::string("Missing Vulkan instance symbol: ") + name;
                return false;
            }
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return true;
        };
        return sym(vkDestroyInstance, "vkDestroyInstance") &&
               sym(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices") &&
               sym(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties") &&
               sym(vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties") &&
               sym(vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties") &&
               sym(vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties") &&
               sym(vkCreateDevice, "vkCreateDevice") &&
               sym(vkGetDeviceProcAddr, "vkGetDeviceProcAddr");
    }

    bool load_device_procs(VkDevice dev, std::string& err) {
        auto sym = [&](auto& fn, const char* name) -> bool {
            PFN_vkVoidFunction p = vkGetDeviceProcAddr(dev, name);
            if (!p) {
                err = std::string("Missing Vulkan device symbol: ") + name;
                return false;
            }
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
            return true;
        };
        return sym(vkDestroyDevice, "vkDestroyDevice") &&
               sym(vkGetDeviceQueue, "vkGetDeviceQueue") &&
               sym(vkCreateBuffer, "vkCreateBuffer") &&
               sym(vkDestroyBuffer, "vkDestroyBuffer") &&
               sym(vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements") &&
               sym(vkAllocateMemory, "vkAllocateMemory") &&
               sym(vkFreeMemory, "vkFreeMemory") &&
               sym(vkBindBufferMemory, "vkBindBufferMemory") &&
               sym(vkMapMemory, "vkMapMemory") &&
               sym(vkUnmapMemory, "vkUnmapMemory") &&
               sym(vkCreateShaderModule, "vkCreateShaderModule") &&
               sym(vkDestroyShaderModule, "vkDestroyShaderModule") &&
               sym(vkCreatePipelineCache, "vkCreatePipelineCache") &&
               sym(vkDestroyPipelineCache, "vkDestroyPipelineCache") &&
               sym(vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout") &&
               sym(vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout") &&
               sym(vkCreatePipelineLayout, "vkCreatePipelineLayout") &&
               sym(vkDestroyPipelineLayout, "vkDestroyPipelineLayout") &&
               sym(vkCreateComputePipelines, "vkCreateComputePipelines") &&
               sym(vkDestroyPipeline, "vkDestroyPipeline") &&
               sym(vkCreateDescriptorPool, "vkCreateDescriptorPool") &&
               sym(vkDestroyDescriptorPool, "vkDestroyDescriptorPool") &&
               sym(vkAllocateDescriptorSets, "vkAllocateDescriptorSets") &&
               sym(vkUpdateDescriptorSets, "vkUpdateDescriptorSets") &&
               sym(vkCreateCommandPool, "vkCreateCommandPool") &&
               sym(vkDestroyCommandPool, "vkDestroyCommandPool") &&
               sym(vkAllocateCommandBuffers, "vkAllocateCommandBuffers") &&
               sym(vkResetCommandBuffer, "vkResetCommandBuffer") &&
               sym(vkBeginCommandBuffer, "vkBeginCommandBuffer") &&
               sym(vkEndCommandBuffer, "vkEndCommandBuffer") &&
               sym(vkCmdBindPipeline, "vkCmdBindPipeline") &&
               sym(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets") &&
               sym(vkCmdPushConstants, "vkCmdPushConstants") &&
               sym(vkCmdDispatch, "vkCmdDispatch") &&
               sym(vkCmdCopyBuffer, "vkCmdCopyBuffer") &&
               sym(vkCmdFillBuffer, "vkCmdFillBuffer") &&
               sym(vkCmdPipelineBarrier, "vkCmdPipelineBarrier") &&
               sym(vkCreateFence, "vkCreateFence") &&
               sym(vkDestroyFence, "vkDestroyFence") &&
               sym(vkResetFences, "vkResetFences") &&
               sym(vkWaitForFences, "vkWaitForFences") &&
               sym(vkQueueSubmit, "vkQueueSubmit") &&
               sym(vkQueueWaitIdle, "vkQueueWaitIdle") &&
               sym(vkDeviceWaitIdle, "vkDeviceWaitIdle");
    }
};

#include "embedded_spirv.h"

enum VkKernelId : int {
    VKK_GATHER_PINS = 0,
    VKK_INTERP_COLLIDER,
    VKK_BUILD_COLL_LEAVES,
    VKK_NORM_COLL,
    VKK_REFIT_BVH_LEVEL,
    VKK_INIT_CLOTH_SIDE,
    VKK_DETECT_CONTACTS,
    VKK_AERODYNAMICS,
    VKK_PREDICT,
    VKK_SOLVE_DIST_GS,
    VKK_SOLVE_DIST_JACOBI,
    VKK_APPLY_JACOBI,
    VKK_SOLVE_BEND_GS,
    VKK_SOLVE_BEND_JACOBI,
    VKK_PINS_TETHERS,
    VKK_SH_COUNT,
    VKK_SH_SCAN_BLOCKS,
    VKK_SH_SCAN_TOP,
    VKK_SH_SCAN_ADD,
    VKK_SH_SCATTER,
    VKK_SH_SOLVE_SC,
    VKK_SH_SOLVE_EE,
    VKK_SH_APPLY_SC,
    VKK_SOLVE_CONTACTS,
    VKK_VOL_ACCUM,
    VKK_VOL_DENOM,
    VKK_VOL_APPLY,
    VKK_UPDATE_VEL,
    VKK_REDUCE_STRETCH,
    VKK_SCATTER_RENDER,
    VKK_COUNT
};

struct VkKernelSpec {
    const uint32_t* spv_words;
    size_t spv_bytes;
    uint32_t num_ssbos;
    uint32_t push_bytes;
};

struct VkCompiledKernel {
    VkDescriptorSetLayout ds_layout = VK_NULL_H;
    VkPipelineLayout pipe_layout = VK_NULL_H;
    VkPipeline pipeline = VK_NULL_H;
    uint32_t num_ssbos = 0;
    uint32_t push_bytes = 0;
};

struct VulkanSharedRuntime {
    std::mutex mtx;
    VulkanApiTable api;
    bool ready = false;

    VkInstance instance = nullptr;
    VkPhysicalDevice phys_dev = nullptr;
    VkDevice device = nullptr;
    VkQueue compute_queue = nullptr;
    uint32_t queue_family = 0;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint64_t total_vram_bytes = 0;

    VkPipelineCache pipeline_cache = VK_NULL_H;
    VkCompiledKernel kernels[VKK_COUNT];

    void shutdown_locked() {
        if (device) {
            if (api.vkDeviceWaitIdle) {
                api.vkDeviceWaitIdle(device);
            } else if (compute_queue && api.vkQueueWaitIdle) {
                api.vkQueueWaitIdle(compute_queue);
            }
            for (int k = 0; k < VKK_COUNT; ++k) {
                if (kernels[k].pipeline && api.vkDestroyPipeline) {
                    api.vkDestroyPipeline(device, kernels[k].pipeline, nullptr);
                    kernels[k].pipeline = VK_NULL_H;
                }
                if (kernels[k].pipe_layout && api.vkDestroyPipelineLayout) {
                    api.vkDestroyPipelineLayout(device, kernels[k].pipe_layout, nullptr);
                    kernels[k].pipe_layout = VK_NULL_H;
                }
                if (kernels[k].ds_layout && api.vkDestroyDescriptorSetLayout) {
                    api.vkDestroyDescriptorSetLayout(device, kernels[k].ds_layout, nullptr);
                    kernels[k].ds_layout = VK_NULL_H;
                }
                kernels[k].num_ssbos = 0;
                kernels[k].push_bytes = 0;
            }
            if (pipeline_cache && api.vkDestroyPipelineCache) {
                api.vkDestroyPipelineCache(device, pipeline_cache, nullptr);
                pipeline_cache = VK_NULL_H;
            }
            if (api.vkDestroyDevice) {
                api.vkDestroyDevice(device, nullptr);
            }
            device = nullptr;
            compute_queue = nullptr;
        }
        if (instance) {
            if (api.vkDestroyInstance) {
                api.vkDestroyInstance(instance, nullptr);
            }
            instance = nullptr;
        }
        phys_dev = nullptr;
        queue_family = 0;
        total_vram_bytes = 0;
        ready = false;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mtx);
        shutdown_locked();
    }

    bool ensure_ready(std::string& err) {
        std::lock_guard<std::mutex> lock(mtx);
        if (ready) return true;
        // Clean up any leftover handles from a previous aborted init attempt
        shutdown_locked();
        if (!api.load_library(err)) return false;

        // Check VK_KHR_portability_enumeration for macOS MoltenVK compatibility
        bool has_portability_enum = false;
        if (api.vkEnumerateInstanceExtensionProperties) {
            uint32_t ext_cnt = 0;
            if (api.vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, nullptr) == VK_SUCCESS_V && ext_cnt > 0) {
                std::vector<VkExtensionProperties> exts(ext_cnt);
                api.vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, exts.data());
                for (const auto& e : exts) {
                    if (std::strcmp(e.extensionName, "VK_KHR_portability_enumeration") == 0) {
                        has_portability_enum = true;
                        break;
                    }
                }
            }
        }

        VkApplicationInfo app{};
        app.sType = VK_STYPE_APPLICATION_INFO;
        app.pApplicationName = "GPU_XPBD_Cloth";
        app.applicationVersion = VK_MAKE_API_VER(0, 0, 1, 0);
        app.pEngineName = "GpuXpbdUniversal";
        app.engineVersion = VK_MAKE_API_VER(0, 0, 1, 0);
        app.apiVersion = VK_MAKE_API_VER(0, 1, 1, 0);

        std::vector<const char*> inst_exts;
        VkFlags inst_flags = 0;
        if (has_portability_enum) {
            inst_exts.push_back("VK_KHR_portability_enumeration");
            inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR_V;
        }

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STYPE_INSTANCE_CREATE_INFO;
        ici.flags = inst_flags;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();

        int32_t rc = api.vkCreateInstance(&ici, nullptr, &instance);
        if (rc != VK_SUCCESS_V || !instance) {
            // Fallback to Vulkan 1.0 instance header if an older loader rejects 1.1
            app.apiVersion = VK_MAKE_API_VER(0, 1, 0, 0);
            rc = api.vkCreateInstance(&ici, nullptr, &instance);
            if (rc != VK_SUCCESS_V || !instance) {
                err = "vkCreateInstance failed with code " + std::to_string(rc);
                return false;
            }
        }

        if (!api.load_instance_procs(instance, err)) {
            shutdown_locked();
            return false;
        }

        uint32_t pdev_cnt = 0;
        if (api.vkEnumeratePhysicalDevices(instance, &pdev_cnt, nullptr) != VK_SUCCESS_V || pdev_cnt == 0) {
            err = "No Vulkan-capable GPU devices enumerated";
            shutdown_locked();
            return false;
        }
        std::vector<VkPhysicalDevice> pdevs(pdev_cnt);
        api.vkEnumeratePhysicalDevices(instance, &pdev_cnt, pdevs.data());

        long long best_score = -1;
        for (VkPhysicalDevice pd : pdevs) {
            VkPhysicalDeviceProperties p{};
            VkPhysicalDeviceMemoryProperties mp{};
            api.vkGetPhysicalDeviceProperties(pd, &p);
            api.vkGetPhysicalDeviceMemoryProperties(pd, &mp);
            if (p.limits.maxPerStageDescriptorStorageBuffers < 28) continue;

            uint32_t qf_cnt = 0;
            api.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, nullptr);
            if (qf_cnt == 0) continue;
            std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
            api.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_cnt, qfs.data());

            int chosen_qf = -1;
            for (uint32_t q = 0; q < qf_cnt; ++q) {
                if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT_V) && qfs[q].queueCount > 0) {
                    chosen_qf = static_cast<int>(q);
                    // Prefer a general graphics+compute queue or dedicated compute queue (both support vkCmdFillBuffer)
                    if (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT_V) break;
                }
            }
            if (chosen_qf < 0) continue;

            uint64_t vram = 0;
            for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
                if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT_V) {
                    vram = std::max<uint64_t>(vram, mp.memoryHeaps[h].size);
                }
            }

            long long type_bonus = 0;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU_V) type_bonus = 1000000LL;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU_V) type_bonus = 100000LL;
            else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU_V) type_bonus = 50000LL;

            long long score = type_bonus + static_cast<long long>(vram / (1024ULL * 1024ULL));
            if (score > best_score) {
                best_score = score;
                phys_dev = pd;
                queue_family = static_cast<uint32_t>(chosen_qf);
                props = p;
                mem_props = mp;
                total_vram_bytes = vram;
            }
        }

        if (!phys_dev) {
            err = "No suitable Vulkan compute GPU found (requires >=27 storage buffers per stage)";
            shutdown_locked();
            return false;
        }

        // Enable VK_KHR_portability_subset automatically when running on macOS MoltenVK
        std::vector<const char*> dev_exts;
        uint32_t dext_cnt = 0;
        if (api.vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &dext_cnt, nullptr) == VK_SUCCESS_V && dext_cnt > 0) {
            std::vector<VkExtensionProperties> dexts(dext_cnt);
            api.vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &dext_cnt, dexts.data());
            for (const auto& de : dexts) {
                if (std::strcmp(de.extensionName, "VK_KHR_portability_subset") == 0) {
                    dev_exts.push_back("VK_KHR_portability_subset");
                    break;
                }
            }
        }

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

        rc = api.vkCreateDevice(phys_dev, &dci, nullptr, &device);
        if (rc != VK_SUCCESS_V || !device) {
            err = "vkCreateDevice failed with code " + std::to_string(rc);
            shutdown_locked();
            return false;
        }

        if (!api.load_device_procs(device, err)) {
            shutdown_locked();
            return false;
        }
        api.vkGetDeviceQueue(device, queue_family, 0, &compute_queue);

        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STYPE_PIPELINE_CACHE_CREATE_INFO;
        api.vkCreatePipelineCache(device, &pcci, nullptr, &pipeline_cache);

        if (!compile_all_pipelines(err)) {
            shutdown_locked();
            return false;
        }
        ready = true;
        return true;
    }

    bool compile_all_pipelines(std::string& err) {
        #define SPEC_ENTRY(arr, n_ssbo, pc_sz) VkKernelSpec{arr, sizeof(arr), n_ssbo, pc_sz}
        const VkKernelSpec specs[VKK_COUNT] = {
            SPEC_ENTRY(g_spv_gather_pins,       3,  4),
            SPEC_ENTRY(g_spv_interp_collider,   6, 20),
            SPEC_ENTRY(g_spv_build_coll_leaves, 8,  8),
            SPEC_ENTRY(g_spv_norm_coll,         2,  4),
            SPEC_ENTRY(g_spv_refit_bvh_level,   5,  8),
            SPEC_ENTRY(g_spv_init_cloth_side,  19, 16),
            SPEC_ENTRY(g_spv_detect_contacts,  28, 24),
            SPEC_ENTRY(g_spv_aerodynamics,      6,  4),
            SPEC_ENTRY(g_spv_predict,          15, 16),
            SPEC_ENTRY(g_spv_solve_dist_gs,     9, 24),
            SPEC_ENTRY(g_spv_solve_dist_jacobi,11, 24),
            SPEC_ENTRY(g_spv_apply_jacobi,      3,  8),
            SPEC_ENTRY(g_spv_solve_bend_gs,     9, 16),
            SPEC_ENTRY(g_spv_solve_bend_jacobi,11, 16),
            SPEC_ENTRY(g_spv_pins_tethers,     12, 16),
            SPEC_ENTRY(g_spv_sh_count,          5, 12),
            SPEC_ENTRY(g_spv_sh_scan_blocks,    3,  0),
            SPEC_ENTRY(g_spv_sh_scan_top,       1,  4),
            SPEC_ENTRY(g_spv_sh_scan_add,       3,  0),
            SPEC_ENTRY(g_spv_sh_scatter,        4, 12),
            SPEC_ENTRY(g_spv_sh_solve_sc,      18, 28),
            SPEC_ENTRY(g_spv_sh_solve_ee,      18, 28),
            SPEC_ENTRY(g_spv_sh_apply_sc,       5,  8),
            SPEC_ENTRY(g_spv_solve_contacts,   12, 12),
            SPEC_ENTRY(g_spv_vol_accum,         7,  4),
            SPEC_ENTRY(g_spv_vol_denom,         6,  4),
            SPEC_ENTRY(g_spv_vol_apply,         7,  8),
            SPEC_ENTRY(g_spv_update_vel,       15, 16),
            SPEC_ENTRY(g_spv_reduce_stretch,    6,  4),
            SPEC_ENTRY(g_spv_scatter_render,    5,  4),
        };
        #undef SPEC_ENTRY

        VkShaderModule modules[VKK_COUNT] = {};
        VkComputePipelineCreateInfo cpcis[VKK_COUNT] = {};

        auto destroy_temp_modules = [&]() {
            for (int m = 0; m < VKK_COUNT; ++m) {
                if (modules[m]) {
                    api.vkDestroyShaderModule(device, modules[m], nullptr);
                    modules[m] = VK_NULL_H;
                }
            }
        };

        for (int k = 0; k < VKK_COUNT; ++k) {
            kernels[k].num_ssbos = specs[k].num_ssbos;
            kernels[k].push_bytes = specs[k].push_bytes;

            std::vector<VkDescriptorSetLayoutBinding> bindings(specs[k].num_ssbos);
            for (uint32_t b = 0; b < specs[k].num_ssbos; ++b) {
                bindings[b].binding = b;
                bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_V;
                bindings[b].descriptorCount = 1;
                bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT_V;
                bindings[b].pImmutableSamplers = nullptr;
            }

            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.bindingCount = specs[k].num_ssbos;
            dslci.pBindings = bindings.data();
            if (api.vkCreateDescriptorSetLayout(device, &dslci, nullptr, &kernels[k].ds_layout) != VK_SUCCESS_V) {
                err = "vkCreateDescriptorSetLayout failed for kernel " + std::to_string(k);
                destroy_temp_modules();
                return false;
            }

            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT_V;
            pcr.offset = 0;
            pcr.size = specs[k].push_bytes;

            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &kernels[k].ds_layout;
            plci.pushConstantRangeCount = (specs[k].push_bytes > 0) ? 1U : 0U;
            plci.pPushConstantRanges = (specs[k].push_bytes > 0) ? &pcr : nullptr;
            if (api.vkCreatePipelineLayout(device, &plci, nullptr, &kernels[k].pipe_layout) != VK_SUCCESS_V) {
                err = "vkCreatePipelineLayout failed for kernel " + std::to_string(k);
                destroy_temp_modules();
                return false;
            }

            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = specs[k].spv_bytes;
            smci.pCode = specs[k].spv_words;
            if (api.vkCreateShaderModule(device, &smci, nullptr, &modules[k]) != VK_SUCCESS_V) {
                err = "vkCreateShaderModule failed for kernel " + std::to_string(k);
                destroy_temp_modules();
                return false;
            }

            cpcis[k].sType = VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpcis[k].stage.sType = VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpcis[k].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT_V;
            cpcis[k].stage.module = modules[k];
            cpcis[k].stage.pName = "main";
            cpcis[k].layout = kernels[k].pipe_layout;
            cpcis[k].basePipelineIndex = -1;
        }

        VkPipeline out_pipes[VKK_COUNT] = {};
        int32_t rc = api.vkCreateComputePipelines(device, pipeline_cache, VKK_COUNT, cpcis, nullptr, out_pipes);
        destroy_temp_modules();
        for (int k = 0; k < VKK_COUNT; ++k) {
            kernels[k].pipeline = out_pipes[k];
        }
        if (rc != VK_SUCCESS_V) {
            err = "vkCreateComputePipelines failed with code " + std::to_string(rc);
            return false;
        }
        return true;
    }

    int find_memory_type(uint32_t type_bits, VkFlags required_props, VkFlags preferred_props = 0) const {
        if (preferred_props != 0) {
            VkFlags want = required_props | preferred_props;
            for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
                if ((type_bits & (1U << i)) && ((mem_props.memoryTypes[i].propertyFlags & want) == want)) {
                    return static_cast<int>(i);
                }
            }
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1U << i)) && ((mem_props.memoryTypes[i].propertyFlags & required_props) == required_props)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }
};

inline VulkanSharedRuntime g_vk;
