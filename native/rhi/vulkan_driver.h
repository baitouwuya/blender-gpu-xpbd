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
#include <type_traits>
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
constexpr int32_t VK_INCOMPLETE_V = 5;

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
static_assert(offsetof(VkPhysicalDeviceProperties, vendorID) == 8, "VkPhysicalDeviceProperties::vendorID ABI mismatch");
static_assert(offsetof(VkPhysicalDeviceProperties, deviceID) == 12, "VkPhysicalDeviceProperties::deviceID ABI mismatch");
static_assert(offsetof(VkPhysicalDeviceProperties, pipelineCacheUUID) == 276, "VkPhysicalDeviceProperties::pipelineCacheUUID ABI mismatch");
static_assert(sizeof(VkBuffer) == 8 && sizeof(VkPipelineCache) == 8, "Vulkan non-dispatchable handle ABI mismatch");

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
static_assert(sizeof(VkPipelineCacheCreateInfo) == 40, "VkPipelineCacheCreateInfo ABI mismatch");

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
static_assert(sizeof(VkDescriptorBufferInfo) == 24, "VkDescriptorBufferInfo ABI mismatch");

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
    int32_t (VKAPI_PTR* vkGetPipelineCacheData)(VkDevice, VkPipelineCache, size_t*, void*) = nullptr;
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
        const bool device_procs_loaded = sym(vkDestroyDevice, "vkDestroyDevice") &&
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
        vkGetPipelineCacheData = reinterpret_cast<decltype(vkGetPipelineCacheData)>(
            vkGetDeviceProcAddr(dev, "vkGetPipelineCacheData")
        );
        return device_procs_loaded;
    }
};
