//! Pure-Zig dynamic Vulkan 1.2/1.3/1.4 compute backend for Zest Layer 0.
//!
//! Loads `libvulkan.so.1` at runtime via `std.DynLib` with zero C headers and
//! zero link-time library dependencies. Implements the "No Graphics API" model:
//! - Requires Vulkan 1.2+ core `bufferDeviceAddress`, `timelineSemaphore`, and
//!   `shaderInt64`.
//! - Uses zero descriptor sets, zero descriptor pools, and zero buffer views.
//! - Passes 64-bit `PhysicalStorageBuffer64` device pointers and scalars through
//!   a single push-constant block per compute pipeline (up to 128 bytes).
//! - Prefers hardware GPUs (`discrete_gpu` / `integrated_gpu`, e.g., AMD RADV)
//!   over software rasterizers such as `llvmpipe`.

const std = @import("../../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const gpu = @import("../gpu.zig");
const schedule = @import("schedule.zest");

const DevicePtr = gpu.DevicePtr;
const BufferUsage = gpu.BufferUsage;
const DispatchDims = gpu.DispatchDims;
const BarrierScope = gpu.BarrierScope;
const TimelineTicket = gpu.TimelineTicket;
const DeviceInfo = gpu.DeviceInfo;
const DeviceType = gpu.DeviceType;

/// Options controlling Vulkan device selection and loader path.
pub const Options = struct {
    lib_name: [:0]const u8 = "libvulkan.so.1",
    prefer_hardware: bool = true,
};

/// Raw allocation metadata returned to `gpu.Device`.
pub const RawBuffer = gpu.RawBuffer;

/// Errors produced by dynamic Vulkan loading and runtime operations.
pub const VulkanError = error{
    VulkanLoaderUnavailable,
    VulkanSymbolMissing,
    VulkanNoSuitableDevice,
    VulkanCallFailed,
    VulkanNoMemoryType,
    VulkanOutOfDeviceMemory,
    InvalidPushConstantSize,
    InvalidPipelineHandle,
    InvalidTimelineTicket,
    CommandBufferNotEnded,
    CommandBufferAlreadyEnded,
    CommandBufferAlreadySubmitted,
    CommandBufferOwnerMismatch,
    UnsupportedAlignment,
    UnsupportedNonCoherentMapping,
    UnsupportedHostImportUsage,
    ExternalMemoryHostUnavailable,
    InvalidExternalHandle,
    MissingTransferUsage,
    GpuOutOfBounds,
    OverlappingCopy,
    OutOfMemory,
};

// --- Minimal Vulkan 1.2+ C ABI declarations (64-bit LP64 Linux) ---

const VkBool32 = u32;
const VkFlags = u32;
const VkDeviceSize = u64;
const VkResult = i32;
const VkStructureType = i32;

const VK_TRUE: VkBool32 = 1;
const VK_FALSE: VkBool32 = 0;
const VK_SUCCESS: VkResult = 0;
const VK_INCOMPLETE: VkResult = 5;
const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
const VK_ERROR_INVALID_EXTERNAL_HANDLE: VkResult = -1000072003;
const VK_WHOLE_SIZE: VkDeviceSize = std.math.maxInt(u64);

const VkInstance = *opaque {};
const VkPhysicalDevice = *opaque {};
const VkDevice = *opaque {};
const VkQueue = *opaque {};
const VkCommandBuffer = *opaque {};

const VkDeviceMemory = u64;
const VkBuffer = u64;
const VkSemaphore = u64;
const VkCommandPool = u64;
const VkShaderModule = u64;
const VkPipelineLayout = u64;
const VkPipeline = u64;
const VkPipelineCache = u64;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: VkStructureType = 9;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: VkStructureType = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: VkStructureType = 51;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1000059000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1000059001;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: VkStructureType = 1000060000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO: VkStructureType = 1000071002;
const VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES: VkStructureType = 1000071003;
const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: VkStructureType = 1000072000;
const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: VkStructureType = 1000178000;
const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: VkStructureType = 1000178001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: VkStructureType = 1000178002;
const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: VkStructureType = 1000207002;
const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1000207003;
const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: VkStructureType = 1000207004;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: VkStructureType = 1000244001;

const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x0000_0001;
const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;

const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;
const VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD: VkFlags = 0x0000_0080;
const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: VkFlags = 0x0000_0080;
const VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT: VkFlags = 0x0000_0004;
const VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME: [:0]const u8 = "VK_EXT_external_memory_host";

const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;

const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
const VK_SHARING_MODE_EXCLUSIVE: i32 = 0;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: i32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: i32 = 1;
const VK_SEMAPHORE_TYPE_TIMELINE: i32 = 1;

const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;
const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: VkFlags = 0x0001_0000;

const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;
const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x0000_4000;
const VK_ACCESS_MEMORY_READ_BIT: VkFlags = 0x0000_8000;
const VK_ACCESS_MEMORY_WRITE_BIT: VkFlags = 0x0001_0000;

const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
const VK_MAX_EXTENSION_NAME_SIZE: usize = 256;
const VK_UUID_SIZE: usize = 16;
const VK_MAX_MEMORY_TYPES: usize = 32;
const VK_MAX_MEMORY_HEAPS: usize = 16;

const VkApplicationInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = 0,
};

const VkInstanceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pApplicationInfo: ?*const VkApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

const VkExtent3D = extern struct {
    width: u32,
    height: u32,
    depth: u32,
};

const VkQueueFamilyProperties = extern struct {
    queueFlags: VkFlags,
    queueCount: u32,
    timestampValidBits: u32,
    minImageTransferGranularity: VkExtent3D,
};

const VkPhysicalDeviceFeatures = extern struct {
    robustBufferAccess: VkBool32 = 0,
    fullDrawIndexUint32: VkBool32 = 0,
    imageCubeArray: VkBool32 = 0,
    independentBlend: VkBool32 = 0,
    geometryShader: VkBool32 = 0,
    tessellationShader: VkBool32 = 0,
    sampleRateShading: VkBool32 = 0,
    dualSrcBlend: VkBool32 = 0,
    logicOp: VkBool32 = 0,
    multiDrawIndirect: VkBool32 = 0,
    drawIndirectFirstInstance: VkBool32 = 0,
    depthClamp: VkBool32 = 0,
    depthBiasClamp: VkBool32 = 0,
    fillModeNonSolid: VkBool32 = 0,
    depthBounds: VkBool32 = 0,
    wideLines: VkBool32 = 0,
    largePoints: VkBool32 = 0,
    alphaToOne: VkBool32 = 0,
    multiViewport: VkBool32 = 0,
    samplerAnisotropy: VkBool32 = 0,
    textureCompressionETC2: VkBool32 = 0,
    textureCompressionASTC_LDR: VkBool32 = 0,
    textureCompressionBC: VkBool32 = 0,
    occlusionQueryPrecise: VkBool32 = 0,
    pipelineStatisticsQuery: VkBool32 = 0,
    vertexPipelineStoresAndAtomics: VkBool32 = 0,
    fragmentStoresAndAtomics: VkBool32 = 0,
    shaderTessellationAndGeometryPointSize: VkBool32 = 0,
    shaderImageGatherExtended: VkBool32 = 0,
    shaderStorageImageExtendedFormats: VkBool32 = 0,
    shaderStorageImageMultisample: VkBool32 = 0,
    shaderStorageImageReadWithoutFormat: VkBool32 = 0,
    shaderStorageImageWriteWithoutFormat: VkBool32 = 0,
    shaderUniformBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderSampledImageArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageImageArrayDynamicIndexing: VkBool32 = 0,
    shaderClipDistance: VkBool32 = 0,
    shaderCullDistance: VkBool32 = 0,
    shaderFloat64: VkBool32 = 0,
    shaderInt64: VkBool32 = 0,
    shaderInt16: VkBool32 = 0,
    shaderResourceResidency: VkBool32 = 0,
    shaderResourceMinLod: VkBool32 = 0,
    sparseBinding: VkBool32 = 0,
    sparseResidencyBuffer: VkBool32 = 0,
    sparseResidencyImage2D: VkBool32 = 0,
    sparseResidencyImage3D: VkBool32 = 0,
    sparseResidency2Samples: VkBool32 = 0,
    sparseResidency4Samples: VkBool32 = 0,
    sparseResidency8Samples: VkBool32 = 0,
    sparseResidency16Samples: VkBool32 = 0,
    sparseResidencyAliased: VkBool32 = 0,
    variableMultisampleRate: VkBool32 = 0,
    inheritedQueries: VkBool32 = 0,
};

const VkPhysicalDeviceFeatures2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    pNext: ?*anyopaque = null,
    features: VkPhysicalDeviceFeatures = .{},
};

const VkPhysicalDeviceVulkan12Features = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    pNext: ?*anyopaque = null,
    samplerMirrorClampToEdge: VkBool32 = 0,
    drawIndirectCount: VkBool32 = 0,
    storageBuffer8BitAccess: VkBool32 = 0,
    uniformAndStorageBuffer8BitAccess: VkBool32 = 0,
    storagePushConstant8: VkBool32 = 0,
    shaderBufferInt64Atomics: VkBool32 = 0,
    shaderSharedInt64Atomics: VkBool32 = 0,
    shaderFloat16: VkBool32 = 0,
    shaderInt8: VkBool32 = 0,
    descriptorIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayDynamicIndexing: VkBool32 = 0,
    shaderUniformBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderSampledImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageImageArrayNonUniformIndexing: VkBool32 = 0,
    shaderInputAttachmentArrayNonUniformIndexing: VkBool32 = 0,
    shaderUniformTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    shaderStorageTexelBufferArrayNonUniformIndexing: VkBool32 = 0,
    descriptorBindingUniformBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingSampledImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageImageUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUniformTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingStorageTexelBufferUpdateAfterBind: VkBool32 = 0,
    descriptorBindingUpdateUnusedWhilePending: VkBool32 = 0,
    descriptorBindingPartiallyBound: VkBool32 = 0,
    descriptorBindingVariableDescriptorCount: VkBool32 = 0,
    runtimeDescriptorArray: VkBool32 = 0,
    samplerFilterMinmax: VkBool32 = 0,
    scalarBlockLayout: VkBool32 = 0,
    imagelessFramebuffer: VkBool32 = 0,
    uniformBufferStandardLayout: VkBool32 = 0,
    shaderSubgroupExtendedTypes: VkBool32 = 0,
    separateDepthStencilLayouts: VkBool32 = 0,
    hostQueryReset: VkBool32 = 0,
    timelineSemaphore: VkBool32 = 0,
    bufferDeviceAddress: VkBool32 = 0,
    bufferDeviceAddressCaptureReplay: VkBool32 = 0,
    bufferDeviceAddressMultiDevice: VkBool32 = 0,
    vulkanMemoryModel: VkBool32 = 0,
    vulkanMemoryModelDeviceScope: VkBool32 = 0,
    vulkanMemoryModelAvailabilityVisibilityChains: VkBool32 = 0,
    shaderOutputViewportIndex: VkBool32 = 0,
    shaderOutputLayer: VkBool32 = 0,
    subgroupBroadcastDynamicId: VkBool32 = 0,
};

const VkPhysicalDeviceLimits = extern struct {
    maxImageDimension1D: u32,
    maxImageDimension2D: u32,
    maxImageDimension3D: u32,
    maxImageDimensionCube: u32,
    maxImageArrayLayers: u32,
    maxTexelBufferElements: u32,
    maxUniformBufferRange: u32,
    maxStorageBufferRange: u32,
    maxPushConstantsSize: u32,
    maxMemoryAllocationCount: u32,
    maxSamplerAllocationCount: u32,
    bufferImageGranularity: VkDeviceSize,
    sparseAddressSpaceSize: VkDeviceSize,
    maxBoundDescriptorSets: u32,
    maxPerStageDescriptorSamplers: u32,
    maxPerStageDescriptorUniformBuffers: u32,
    maxPerStageDescriptorStorageBuffers: u32,
    maxPerStageDescriptorSampledImages: u32,
    maxPerStageDescriptorStorageImages: u32,
    maxPerStageDescriptorInputAttachments: u32,
    maxPerStageResources: u32,
    maxDescriptorSetSamplers: u32,
    maxDescriptorSetUniformBuffers: u32,
    maxDescriptorSetUniformBuffersDynamic: u32,
    maxDescriptorSetStorageBuffers: u32,
    maxDescriptorSetStorageBuffersDynamic: u32,
    maxDescriptorSetSampledImages: u32,
    maxDescriptorSetStorageImages: u32,
    maxDescriptorSetInputAttachments: u32,
    maxVertexInputAttributes: u32,
    maxVertexInputBindings: u32,
    maxVertexInputAttributeOffset: u32,
    maxVertexInputBindingStride: u32,
    maxVertexOutputComponents: u32,
    maxTessellationGenerationLevel: u32,
    maxTessellationPatchSize: u32,
    maxTessellationControlPerVertexInputComponents: u32,
    maxTessellationControlPerVertexOutputComponents: u32,
    maxTessellationControlPerPatchOutputComponents: u32,
    maxTessellationControlTotalOutputComponents: u32,
    maxTessellationEvaluationInputComponents: u32,
    maxTessellationEvaluationOutputComponents: u32,
    maxGeometryShaderInvocations: u32,
    maxGeometryInputComponents: u32,
    maxGeometryOutputComponents: u32,
    maxGeometryOutputVertices: u32,
    maxGeometryTotalOutputComponents: u32,
    maxFragmentInputComponents: u32,
    maxFragmentOutputAttachments: u32,
    maxFragmentDualSrcAttachments: u32,
    maxFragmentCombinedOutputResources: u32,
    maxComputeSharedMemorySize: u32,
    maxComputeWorkGroupCount: [3]u32,
    maxComputeWorkGroupInvocations: u32,
    maxComputeWorkGroupSize: [3]u32,
    subPixelPrecisionBits: u32,
    subTexelPrecisionBits: u32,
    mipmapPrecisionBits: u32,
    maxDrawIndexedIndexValue: u32,
    maxDrawIndirectCount: u32,
    maxSamplerLodBias: f32,
    maxSamplerAnisotropy: f32,
    maxViewports: u32,
    maxViewportDimensions: [2]u32,
    viewportBoundsRange: [2]f32,
    viewportSubPixelBits: u32,
    minMemoryMapAlignment: usize,
    minTexelBufferOffsetAlignment: VkDeviceSize,
    minUniformBufferOffsetAlignment: VkDeviceSize,
    minStorageBufferOffsetAlignment: VkDeviceSize,
    minTexelOffset: i32,
    maxTexelOffset: u32,
    minTexelGatherOffset: i32,
    maxTexelGatherOffset: u32,
    minInterpolationOffset: f32,
    maxInterpolationOffset: f32,
    subPixelInterpolationOffsetBits: u32,
    maxFramebufferWidth: u32,
    maxFramebufferHeight: u32,
    maxFramebufferLayers: u32,
    framebufferColorSampleCounts: VkFlags,
    framebufferDepthSampleCounts: VkFlags,
    framebufferStencilSampleCounts: VkFlags,
    framebufferNoAttachmentsSampleCounts: VkFlags,
    maxColorAttachments: u32,
    sampledImageColorSampleCounts: VkFlags,
    sampledImageIntegerSampleCounts: VkFlags,
    sampledImageDepthSampleCounts: VkFlags,
    sampledImageStencilSampleCounts: VkFlags,
    storageImageSampleCounts: VkFlags,
    maxSampleMaskWords: u32,
    timestampComputeAndGraphics: VkBool32,
    timestampPeriod: f32,
    maxClipDistances: u32,
    maxCullDistances: u32,
    maxCombinedClipAndCullDistances: u32,
    discreteQueuePriorities: u32,
    pointSizeRange: [2]f32,
    lineWidthRange: [2]f32,
    pointSizeGranularity: f32,
    lineWidthGranularity: f32,
    strictLines: VkBool32,
    standardSampleLocations: VkBool32,
    optimalBufferCopyOffsetAlignment: VkDeviceSize,
    optimalBufferCopyRowPitchAlignment: VkDeviceSize,
    nonCoherentAtomSize: VkDeviceSize,
};

const VkPhysicalDeviceSparseProperties = extern struct {
    residencyStandard2DBlockShape: VkBool32,
    residencyStandard2DMultisampleBlockShape: VkBool32,
    residencyStandard3DBlockShape: VkBool32,
    residencyAlignedMipSize: VkBool32,
    residencyNonResidentStrict: VkBool32,
};

const VkPhysicalDeviceProperties = extern struct {
    apiVersion: u32,
    driverVersion: u32,
    vendorID: u32,
    deviceID: u32,
    deviceType: i32,
    deviceName: [VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]u8,
    pipelineCacheUUID: [VK_UUID_SIZE]u8,
    limits: VkPhysicalDeviceLimits,
    sparseProperties: VkPhysicalDeviceSparseProperties,
};

const VkExtensionProperties = extern struct {
    extensionName: [VK_MAX_EXTENSION_NAME_SIZE]u8,
    specVersion: u32,
};

const VkPhysicalDeviceProperties2 = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    pNext: ?*anyopaque = null,
    properties: VkPhysicalDeviceProperties = undefined,
};

const VkPhysicalDeviceExternalMemoryHostPropertiesEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    minImportedHostPointerAlignment: VkDeviceSize = 0,
};

const VkExternalMemoryBufferCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    handleTypes: VkFlags = 0,
};

const VkPhysicalDeviceExternalBufferInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    usage: VkFlags = 0,
    handleType: VkFlags = 0,
};

const VkExternalMemoryProperties = extern struct {
    externalMemoryFeatures: VkFlags = 0,
    exportFromImportedHandleTypes: VkFlags = 0,
    compatibleHandleTypes: VkFlags = 0,
};

const VkExternalBufferProperties = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
    pNext: ?*anyopaque = null,
    externalMemoryProperties: VkExternalMemoryProperties = .{},
};

const VkImportMemoryHostPointerInfoEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
    pNext: ?*const anyopaque = null,
    handleType: VkFlags = 0,
    pHostPointer: ?*anyopaque = null,
};

const VkMemoryHostPointerPropertiesEXT = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
    pNext: ?*anyopaque = null,
    memoryTypeBits: u32 = 0,
};

const VkMemoryType = extern struct {
    propertyFlags: VkFlags,
    heapIndex: u32,
};

const VkMemoryHeap = extern struct {
    size: VkDeviceSize,
    flags: VkFlags,
};

const VkPhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32,
    memoryTypes: [VK_MAX_MEMORY_TYPES]VkMemoryType,
    memoryHeapCount: u32,
    memoryHeaps: [VK_MAX_MEMORY_HEAPS]VkMemoryHeap,
};

const VkDeviceQueueCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32,
    queueCount: u32,
    pQueuePriorities: [*]const f32,
};

const VkDeviceCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueCreateInfoCount: u32,
    pQueueCreateInfos: [*]const VkDeviceQueueCreateInfo,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const VkPhysicalDeviceFeatures = null,
};

const VkBufferCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    size: VkDeviceSize,
    usage: VkFlags,
    sharingMode: i32 = VK_SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

const VkMemoryRequirements = extern struct {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memoryTypeBits: u32,
};

const VkMemoryAllocateFlagsInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags,
    deviceMask: u32 = 0,
};

const VkMemoryAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: VkDeviceSize,
    memoryTypeIndex: u32,
};

const VkBufferDeviceAddressInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
    pNext: ?*const anyopaque = null,
    buffer: VkBuffer,
};

const VkSemaphoreTypeCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    semaphoreType: i32 = VK_SEMAPHORE_TYPE_TIMELINE,
    initialValue: u64 = 0,
};

const VkSemaphoreCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
};

const VkTimelineSemaphoreSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreValueCount: u32 = 0,
    pWaitSemaphoreValues: ?[*]const u64 = null,
    signalSemaphoreValueCount: u32 = 0,
    pSignalSemaphoreValues: ?[*]const u64 = null,
};

const VkSubmitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?[*]const VkSemaphore = null,
    pWaitDstStageMask: ?[*]const VkFlags = null,
    commandBufferCount: u32 = 0,
    pCommandBuffers: ?[*]const VkCommandBuffer = null,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?[*]const VkSemaphore = null,
};

const VkSemaphoreWaitInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    semaphoreCount: u32,
    pSemaphores: [*]const VkSemaphore,
    pValues: [*]const u64,
};

const VkCommandPoolCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    queueFamilyIndex: u32,
};

const VkCommandBufferAllocateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: VkCommandPool,
    level: i32 = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount: u32,
};

const VkCommandBufferBeginInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    pInheritanceInfo: ?*const anyopaque = null,
};

const VkShaderModuleCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    codeSize: usize,
    pCode: [*]const u32,
};

const VkPushConstantRange = extern struct {
    stageFlags: VkFlags,
    offset: u32,
    size: u32,
};

const VkPipelineLayoutCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    setLayoutCount: u32 = 0,
    pSetLayouts: ?*const anyopaque = null,
    pushConstantRangeCount: u32 = 0,
    pPushConstantRanges: ?[*]const VkPushConstantRange = null,
};

const VkPipelineShaderStageCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    stage: VkFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    module: VkShaderModule,
    pName: [*:0]const u8,
    pSpecializationInfo: ?*const anyopaque = null,
};

const VkComputePipelineCreateInfo = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: VkFlags = 0,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    basePipelineHandle: VkPipeline = 0,
    basePipelineIndex: i32 = -1,
};

const VkMemoryBarrier = extern struct {
    sType: VkStructureType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: VkFlags,
    dstAccessMask: VkFlags,
};

const VkBufferCopy = extern struct {
    srcOffset: VkDeviceSize,
    dstOffset: VkDeviceSize,
    size: VkDeviceSize,
};

// Verify critical x86_64 LP64 struct layout invariants at compile time.
comptime {
    assert(@sizeOf(usize) == 8);
    assert(@sizeOf(VkPhysicalDeviceFeatures) == 55 * 4);
    assert(@offsetOf(VkPhysicalDeviceFeatures, "shaderInt64") == 40 * 4);
    assert(@offsetOf(VkPhysicalDeviceProperties, "limits") == 296);
    assert(@sizeOf(VkPhysicalDeviceLimits) == 504);
    assert(@sizeOf(VkPhysicalDeviceProperties) == 824);
    assert(@offsetOf(VkPhysicalDeviceMemoryProperties, "memoryTypes") == 4);
    assert(@offsetOf(VkPhysicalDeviceMemoryProperties, "memoryHeaps") == 4 + 32 * 8 + 4);
    assert(@sizeOf(VkPhysicalDeviceMemoryProperties) == 520);
    assert(@sizeOf(VkBufferCopy) == 24);
    assert(@sizeOf(VkMemoryRequirements) == 24);
    assert(@sizeOf(VkExtensionProperties) == 260);
    assert(@sizeOf(VkPhysicalDeviceProperties2) == 840);
    assert(@offsetOf(VkPhysicalDeviceProperties2, "properties") == 16);
    assert(@sizeOf(VkPhysicalDeviceExternalMemoryHostPropertiesEXT) == 24);
    assert(@offsetOf(VkPhysicalDeviceExternalMemoryHostPropertiesEXT, "minImportedHostPointerAlignment") == 16);
    assert(@sizeOf(VkExternalMemoryBufferCreateInfo) == 24);
    assert(@offsetOf(VkExternalMemoryBufferCreateInfo, "handleTypes") == 16);
    assert(@sizeOf(VkPhysicalDeviceExternalBufferInfo) == 32);
    assert(@offsetOf(VkPhysicalDeviceExternalBufferInfo, "usage") == 20);
    assert(@offsetOf(VkPhysicalDeviceExternalBufferInfo, "handleType") == 24);
    assert(@sizeOf(VkExternalMemoryProperties) == 12);
    assert(@sizeOf(VkExternalBufferProperties) == 32);
    assert(@offsetOf(VkExternalBufferProperties, "externalMemoryProperties") == 16);
    assert(@sizeOf(VkImportMemoryHostPointerInfoEXT) == 32);
    assert(@offsetOf(VkImportMemoryHostPointerInfoEXT, "handleType") == 16);
    assert(@offsetOf(VkImportMemoryHostPointerInfoEXT, "pHostPointer") == 24);
    assert(@sizeOf(VkMemoryHostPointerPropertiesEXT) == 24);
    assert(@offsetOf(VkMemoryHostPointerPropertiesEXT, "memoryTypeBits") == 16);
}

// --- Function pointer signatures ---

const PFN_vkVoidFunction = *const fn () callconv(.c) void;
const PFN_vkGetInstanceProcAddr = *const fn (?VkInstance, [*:0]const u8) callconv(.c) ?PFN_vkVoidFunction;
const PFN_vkGetDeviceProcAddr = *const fn (VkDevice, [*:0]const u8) callconv(.c) ?PFN_vkVoidFunction;

const PFN_vkCreateInstance = *const fn (*const VkInstanceCreateInfo, ?*const anyopaque, *VkInstance) callconv(.c) VkResult;
const PFN_vkDestroyInstance = *const fn (VkInstance, ?*const anyopaque) callconv(.c) void;
const PFN_vkEnumeratePhysicalDevices = *const fn (VkInstance, *u32, ?[*]VkPhysicalDevice) callconv(.c) VkResult;
const PFN_vkGetPhysicalDeviceProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties) callconv(.c) void;
const PFN_vkGetPhysicalDeviceProperties2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceProperties2) callconv(.c) void;
const PFN_vkGetPhysicalDeviceExternalBufferProperties = *const fn (VkPhysicalDevice, *const VkPhysicalDeviceExternalBufferInfo, *VkExternalBufferProperties) callconv(.c) void;
const PFN_vkEnumerateDeviceExtensionProperties = *const fn (VkPhysicalDevice, ?[*:0]const u8, *u32, ?[*]VkExtensionProperties) callconv(.c) VkResult;
const PFN_vkGetPhysicalDeviceFeatures2 = *const fn (VkPhysicalDevice, *VkPhysicalDeviceFeatures2) callconv(.c) void;
const PFN_vkGetPhysicalDeviceQueueFamilyProperties = *const fn (VkPhysicalDevice, *u32, ?[*]VkQueueFamilyProperties) callconv(.c) void;
const PFN_vkGetPhysicalDeviceMemoryProperties = *const fn (VkPhysicalDevice, *VkPhysicalDeviceMemoryProperties) callconv(.c) void;
const PFN_vkCreateDevice = *const fn (VkPhysicalDevice, *const VkDeviceCreateInfo, ?*const anyopaque, *VkDevice) callconv(.c) VkResult;

const PFN_vkDestroyDevice = *const fn (VkDevice, ?*const anyopaque) callconv(.c) void;
const PFN_vkGetDeviceQueue = *const fn (VkDevice, u32, u32, *VkQueue) callconv(.c) void;
const PFN_vkDeviceWaitIdle = *const fn (VkDevice) callconv(.c) VkResult;
const PFN_vkCreateBuffer = *const fn (VkDevice, *const VkBufferCreateInfo, ?*const anyopaque, *VkBuffer) callconv(.c) VkResult;
const PFN_vkDestroyBuffer = *const fn (VkDevice, VkBuffer, ?*const anyopaque) callconv(.c) void;
const PFN_vkGetBufferMemoryRequirements = *const fn (VkDevice, VkBuffer, *VkMemoryRequirements) callconv(.c) void;
const PFN_vkAllocateMemory = *const fn (VkDevice, *const VkMemoryAllocateInfo, ?*const anyopaque, *VkDeviceMemory) callconv(.c) VkResult;
const PFN_vkFreeMemory = *const fn (VkDevice, VkDeviceMemory, ?*const anyopaque) callconv(.c) void;
const PFN_vkBindBufferMemory = *const fn (VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) callconv(.c) VkResult;
const PFN_vkMapMemory = *const fn (VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *?*anyopaque) callconv(.c) VkResult;
const PFN_vkUnmapMemory = *const fn (VkDevice, VkDeviceMemory) callconv(.c) void;
const PFN_vkGetBufferDeviceAddress = *const fn (VkDevice, *const VkBufferDeviceAddressInfo) callconv(.c) u64;
const PFN_vkGetMemoryHostPointerPropertiesEXT = *const fn (VkDevice, VkFlags, *const anyopaque, *VkMemoryHostPointerPropertiesEXT) callconv(.c) VkResult;
const PFN_vkCreateSemaphore = *const fn (VkDevice, *const VkSemaphoreCreateInfo, ?*const anyopaque, *VkSemaphore) callconv(.c) VkResult;
const PFN_vkDestroySemaphore = *const fn (VkDevice, VkSemaphore, ?*const anyopaque) callconv(.c) void;
const PFN_vkGetSemaphoreCounterValue = *const fn (VkDevice, VkSemaphore, *u64) callconv(.c) VkResult;
const PFN_vkWaitSemaphores = *const fn (VkDevice, *const VkSemaphoreWaitInfo, u64) callconv(.c) VkResult;
const PFN_vkCreateCommandPool = *const fn (VkDevice, *const VkCommandPoolCreateInfo, ?*const anyopaque, *VkCommandPool) callconv(.c) VkResult;
const PFN_vkDestroyCommandPool = *const fn (VkDevice, VkCommandPool, ?*const anyopaque) callconv(.c) void;
const PFN_vkAllocateCommandBuffers = *const fn (VkDevice, *const VkCommandBufferAllocateInfo, [*]VkCommandBuffer) callconv(.c) VkResult;
const PFN_vkResetCommandBuffer = *const fn (VkCommandBuffer, VkFlags) callconv(.c) VkResult;
const PFN_vkBeginCommandBuffer = *const fn (VkCommandBuffer, *const VkCommandBufferBeginInfo) callconv(.c) VkResult;
const PFN_vkEndCommandBuffer = *const fn (VkCommandBuffer) callconv(.c) VkResult;
const PFN_vkQueueSubmit = *const fn (VkQueue, u32, [*]const VkSubmitInfo, u64) callconv(.c) VkResult;
const PFN_vkCreateShaderModule = *const fn (VkDevice, *const VkShaderModuleCreateInfo, ?*const anyopaque, *VkShaderModule) callconv(.c) VkResult;
const PFN_vkDestroyShaderModule = *const fn (VkDevice, VkShaderModule, ?*const anyopaque) callconv(.c) void;
const PFN_vkCreatePipelineLayout = *const fn (VkDevice, *const VkPipelineLayoutCreateInfo, ?*const anyopaque, *VkPipelineLayout) callconv(.c) VkResult;
const PFN_vkDestroyPipelineLayout = *const fn (VkDevice, VkPipelineLayout, ?*const anyopaque) callconv(.c) void;
const PFN_vkCreateComputePipelines = *const fn (VkDevice, VkPipelineCache, u32, [*]const VkComputePipelineCreateInfo, ?*const anyopaque, [*]VkPipeline) callconv(.c) VkResult;
const PFN_vkDestroyPipeline = *const fn (VkDevice, VkPipeline, ?*const anyopaque) callconv(.c) void;
const PFN_vkCmdBindPipeline = *const fn (VkCommandBuffer, i32, VkPipeline) callconv(.c) void;
const PFN_vkCmdPushConstants = *const fn (VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const anyopaque) callconv(.c) void;
const PFN_vkCmdDispatch = *const fn (VkCommandBuffer, u32, u32, u32) callconv(.c) void;
const PFN_vkCmdPipelineBarrier = *const fn (VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, ?[*]const VkMemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(.c) void;
const PFN_vkCmdCopyBuffer = *const fn (VkCommandBuffer, VkBuffer, VkBuffer, u32, [*]const VkBufferCopy) callconv(.c) void;

const BufferEntry = struct {
    buffer: VkBuffer = 0,
    memory: VkDeviceMemory = 0,
    device_addr: u64 = 0,
    byte_size: usize = 0,
    mapped: ?[*]u8 = null,
    generation: u32 = 1,
    alive: bool = false,
    /// `true` for buffers backed by caller-owned RAM via `VK_EXT_external_memory_host`.
    /// Such entries keep `mapped == null` and never call `vkUnmapMemory` on release.
    is_host_imported: bool = false,
    transfer_src: bool = false,
    transfer_dst: bool = false,
};

const PipelineEntry = struct {
    pipeline: VkPipeline = 0,
    layout: VkPipelineLayout = 0,
    push_const_size: u32 = 0,
    generation: u32 = 1,
    alive: bool = false,
};

const PendingCmd = struct {
    cmd_buf: VkCommandBuffer,
    timeline_value: u64,
};

/// Active Vulkan command buffer recording handle.
pub const CmdBuf = struct {
    vk_cmd: VkCommandBuffer,
    owner: *VulkanDevice,
    ended: bool = false,
    submitted: bool = false,

    /// Binds a push-constant compute pipeline, uploads push bytes, and dispatches `grid`.
    pub fn cmdDispatch(
        self: *CmdBuf,
        pipeline_handle: u64,
        grid: DispatchDims,
        push_bytes: []const u8,
    ) VulkanError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        const entry = try self.owner.lookupPipeline(pipeline_handle);
        if (push_bytes.len != entry.push_const_size) return error.InvalidPushConstantSize;
        if (grid.x == 0 or grid.y == 0 or grid.z == 0) return;

        self.owner.fn_cmdBindPipeline(self.vk_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
        if (push_bytes.len > 0) {
            self.owner.fn_cmdPushConstants(
                self.vk_cmd,
                entry.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                @intCast(push_bytes.len),
                push_bytes.ptr,
            );
        }
        self.owner.fn_cmdDispatch(self.vk_cmd, grid.x, grid.y, grid.z);
    }

    /// Emits a global `VkMemoryBarrier` matching the requested `BarrierScope`.
    pub fn cmdBarrier(self: *CmdBuf, scope: BarrierScope) VulkanError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        const masks = barrierMasks(scope);
        const mem_barrier: VkMemoryBarrier = .{
            .srcAccessMask = masks.src_access,
            .dstAccessMask = masks.dst_access,
        };
        self.owner.fn_cmdPipelineBarrier(
            self.vk_cmd,
            masks.src_stage,
            masks.dst_stage,
            0,
            1,
            @ptrCast(&mem_barrier),
            0,
            null,
            0,
            null,
        );
    }

    /// Resolves both 64-bit `DevicePtr(u8)` ranges against live allocations and
    /// records a `vkCmdCopyBuffer` region.
    pub fn cmdCopyBytes(
        self: *CmdBuf,
        dst: DevicePtr(u8),
        src: DevicePtr(u8),
        byte_len: usize,
    ) VulkanError!void {
        if (self.submitted) return error.CommandBufferAlreadySubmitted;
        if (self.ended) return error.CommandBufferAlreadyEnded;
        if (byte_len == 0) return;

        const src_res = try self.owner.resolveBufferRange(src.addr, byte_len);
        const dst_res = try self.owner.resolveBufferRange(dst.addr, byte_len);
        if (!src_res.transfer_src or !dst_res.transfer_dst) {
            return error.MissingTransferUsage;
        }
        if (src_res.buffer == dst_res.buffer) {
            const src_end = src_res.offset + byte_len;
            const dst_end = dst_res.offset + byte_len;
            if (src_res.offset < dst_end and dst_res.offset < src_end) {
                return error.OverlappingCopy;
            }
        }

        const region: VkBufferCopy = .{
            .srcOffset = src_res.offset,
            .dstOffset = dst_res.offset,
            .size = byte_len,
        };
        self.owner.fn_cmdCopyBuffer(
            self.vk_cmd,
            src_res.buffer,
            dst_res.buffer,
            1,
            @ptrCast(&region),
        );
    }

    /// Returns an unsubmitted command buffer to the device's free pool.
    pub fn deinit(self: *CmdBuf, dev: *VulkanDevice) void {
        if (!self.submitted) {
            assert(self.owner == dev);
            dev.free_cmds.append(dev.allocator, self.vk_cmd) catch {};
            self.submitted = true;
        }
    }
};

/// Live Vulkan 1.2/1.3/1.4 compute device using `bufferDeviceAddress` and push constants.
pub const VulkanDevice = struct {
    allocator: std.mem.Allocator,
    lib: std.DynLib,
    get_instance_proc_addr: PFN_vkGetInstanceProcAddr,
    get_device_proc_addr: PFN_vkGetDeviceProcAddr,

    instance: VkInstance,
    physical_device: VkPhysicalDevice,
    device: VkDevice,
    queue: VkQueue,
    queue_family_index: u32,
    command_pool: VkCommandPool,
    timeline_sem: VkSemaphore,
    next_timeline: u64 = 0,

    info: DeviceInfo,
    caps: schedule.DeviceCaps,
    mem_props: VkPhysicalDeviceMemoryProperties,

    // Device-level entry points resolved via vkGetDeviceProcAddr to skip loader trampolines.
    fn_destroyInstance: PFN_vkDestroyInstance,
    fn_destroyDevice: PFN_vkDestroyDevice,
    fn_deviceWaitIdle: PFN_vkDeviceWaitIdle,
    fn_createBuffer: PFN_vkCreateBuffer,
    fn_destroyBuffer: PFN_vkDestroyBuffer,
    fn_getBufferMemoryRequirements: PFN_vkGetBufferMemoryRequirements,
    fn_allocateMemory: PFN_vkAllocateMemory,
    fn_freeMemory: PFN_vkFreeMemory,
    fn_bindBufferMemory: PFN_vkBindBufferMemory,
    fn_mapMemory: PFN_vkMapMemory,
    fn_unmapMemory: PFN_vkUnmapMemory,
    fn_getBufferDeviceAddress: PFN_vkGetBufferDeviceAddress,
    fn_getPhysicalDeviceExternalBufferProperties: ?PFN_vkGetPhysicalDeviceExternalBufferProperties = null,
    fn_getMemoryHostPointerPropertiesEXT: ?PFN_vkGetMemoryHostPointerPropertiesEXT = null,
    fn_createSemaphore: PFN_vkCreateSemaphore,
    fn_destroySemaphore: PFN_vkDestroySemaphore,
    fn_getSemaphoreCounterValue: PFN_vkGetSemaphoreCounterValue,
    fn_waitSemaphores: PFN_vkWaitSemaphores,
    fn_createCommandPool: PFN_vkCreateCommandPool,
    fn_destroyCommandPool: PFN_vkDestroyCommandPool,
    fn_allocateCommandBuffers: PFN_vkAllocateCommandBuffers,
    fn_resetCommandBuffer: PFN_vkResetCommandBuffer,
    fn_beginCommandBuffer: PFN_vkBeginCommandBuffer,
    fn_endCommandBuffer: PFN_vkEndCommandBuffer,
    fn_queueSubmit: PFN_vkQueueSubmit,
    fn_createShaderModule: PFN_vkCreateShaderModule,
    fn_destroyShaderModule: PFN_vkDestroyShaderModule,
    fn_createPipelineLayout: PFN_vkCreatePipelineLayout,
    fn_destroyPipelineLayout: PFN_vkDestroyPipelineLayout,
    fn_createComputePipelines: PFN_vkCreateComputePipelines,
    fn_destroyPipeline: PFN_vkDestroyPipeline,
    fn_cmdBindPipeline: PFN_vkCmdBindPipeline,
    fn_cmdPushConstants: PFN_vkCmdPushConstants,
    fn_cmdDispatch: PFN_vkCmdDispatch,
    fn_cmdPipelineBarrier: PFN_vkCmdPipelineBarrier,
    fn_cmdCopyBuffer: PFN_vkCmdCopyBuffer,

    buffers: std.ArrayList(BufferEntry) = .empty,
    pipelines: std.ArrayList(PipelineEntry) = .empty,
    free_cmds: std.ArrayList(VkCommandBuffer) = .empty,
    pending_cmds: std.ArrayList(PendingCmd) = .empty,

    /// Loads `libvulkan.so.1`, creates a Vulkan 1.2+ instance, selects the best
    /// compute-capable physical device (preferring hardware GPUs), and enables
    /// `bufferDeviceAddress`, `timelineSemaphore`, and `shaderInt64`.
    pub fn init(allocator: std.mem.Allocator, opts: Options) !VulkanDevice {
        if (builtin.os.tag != .linux) return error.VulkanLoaderUnavailable;

        var lib = std.DynLib.open(opts.lib_name) catch return error.VulkanLoaderUnavailable;
        errdefer lib.close();

        const gipa = lib.lookup(PFN_vkGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse
            return error.VulkanSymbolMissing;

        const fn_createInstance = try loadInstanceFn(PFN_vkCreateInstance, gipa, null, "vkCreateInstance");
        const app_info: VkApplicationInfo = .{
            .pApplicationName = "zest-layer0",
            .applicationVersion = 1,
            .pEngineName = "zest",
            .engineVersion = 1,
            .apiVersion = makeApiVersion(1, 2, 0),
        };
        const inst_ci: VkInstanceCreateInfo = .{
            .pApplicationInfo = &app_info,
        };
        var instance: VkInstance = undefined;
        if (fn_createInstance(&inst_ci, null, &instance) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        const fn_destroyInstance = try loadInstanceFn(PFN_vkDestroyInstance, gipa, instance, "vkDestroyInstance");
        errdefer fn_destroyInstance(instance, null);

        const fn_enumPhys = try loadInstanceFn(PFN_vkEnumeratePhysicalDevices, gipa, instance, "vkEnumeratePhysicalDevices");
        const fn_getProps = try loadInstanceFn(PFN_vkGetPhysicalDeviceProperties, gipa, instance, "vkGetPhysicalDeviceProperties");
        const fn_getProps2 = loadInstanceFn(PFN_vkGetPhysicalDeviceProperties2, gipa, instance, "vkGetPhysicalDeviceProperties2") catch null;
        const fn_getExtBufProps = loadInstanceFn(PFN_vkGetPhysicalDeviceExternalBufferProperties, gipa, instance, "vkGetPhysicalDeviceExternalBufferProperties") catch null;
        const fn_enumDevExts = loadInstanceFn(PFN_vkEnumerateDeviceExtensionProperties, gipa, instance, "vkEnumerateDeviceExtensionProperties") catch null;
        const fn_getFeats2 = try loadInstanceFn(PFN_vkGetPhysicalDeviceFeatures2, gipa, instance, "vkGetPhysicalDeviceFeatures2");
        const fn_getQueues = try loadInstanceFn(PFN_vkGetPhysicalDeviceQueueFamilyProperties, gipa, instance, "vkGetPhysicalDeviceQueueFamilyProperties");
        const fn_getMemProps = try loadInstanceFn(PFN_vkGetPhysicalDeviceMemoryProperties, gipa, instance, "vkGetPhysicalDeviceMemoryProperties");
        const fn_createDevice = try loadInstanceFn(PFN_vkCreateDevice, gipa, instance, "vkCreateDevice");
        const fn_gdpa = try loadInstanceFn(PFN_vkGetDeviceProcAddr, gipa, instance, "vkGetDeviceProcAddr");

        var phys_count: u32 = 0;
        if (fn_enumPhys(instance, &phys_count, null) != VK_SUCCESS or phys_count == 0) {
            return error.VulkanNoSuitableDevice;
        }
        const phys_list = try allocator.alloc(VkPhysicalDevice, phys_count);
        defer allocator.free(phys_list);
        if (fn_enumPhys(instance, &phys_count, phys_list.ptr) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        var picked = try selectPhysicalDevice(
            allocator,
            phys_list[0..phys_count],
            opts.prefer_hardware,
            fn_getProps,
            fn_getProps2,
            fn_enumDevExts,
            fn_getFeats2,
            fn_getQueues,
        );

        var mem_props: VkPhysicalDeviceMemoryProperties = undefined;
        fn_getMemProps(picked.phys, &mem_props);

        const priority: [1]f32 = .{1.0};
        const queue_ci: VkDeviceQueueCreateInfo = .{
            .queueFamilyIndex = picked.queue_family,
            .queueCount = 1,
            .pQueuePriorities = &priority,
        };
        var enable_vk12: VkPhysicalDeviceVulkan12Features = .{
            .timelineSemaphore = VK_TRUE,
            .bufferDeviceAddress = VK_TRUE,
        };
        var enable_feats2: VkPhysicalDeviceFeatures2 = .{
            .pNext = &enable_vk12,
            .features = .{
                .shaderInt64 = VK_TRUE,
            },
        };
        const host_ext_names = [_][*:0]const u8{VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME.ptr};
        const dev_ci: VkDeviceCreateInfo = .{
            .pNext = &enable_feats2,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = @ptrCast(&queue_ci),
            .enabledExtensionCount = if (picked.info.has_external_memory_host) host_ext_names.len else 0,
            .ppEnabledExtensionNames = if (picked.info.has_external_memory_host) &host_ext_names else null,
        };
        var device: VkDevice = undefined;
        if (fn_createDevice(picked.phys, &dev_ci, null, &device) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        const fn_destroyDevice = try loadDeviceFn(PFN_vkDestroyDevice, fn_gdpa, device, "vkDestroyDevice");
        errdefer fn_destroyDevice(device, null);
        const fn_getDeviceQueue = try loadDeviceFn(PFN_vkGetDeviceQueue, fn_gdpa, device, "vkGetDeviceQueue");
        const fn_getHostPtrProps: ?PFN_vkGetMemoryHostPointerPropertiesEXT = if (picked.info.has_external_memory_host)
            loadDeviceFn(PFN_vkGetMemoryHostPointerPropertiesEXT, fn_gdpa, device, "vkGetMemoryHostPointerPropertiesEXT") catch null
        else
            null;
        if (fn_getHostPtrProps == null) {
            picked.info.has_external_memory_host = false;
            picked.info.min_host_import_align = 0;
        }

        var queue: VkQueue = undefined;
        fn_getDeviceQueue(device, picked.queue_family, 0, &queue);

        const fn_createCommandPool = try loadDeviceFn(PFN_vkCreateCommandPool, fn_gdpa, device, "vkCreateCommandPool");
        const fn_destroyCommandPool = try loadDeviceFn(PFN_vkDestroyCommandPool, fn_gdpa, device, "vkDestroyCommandPool");
        const pool_ci: VkCommandPoolCreateInfo = .{
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = picked.queue_family,
        };
        var command_pool: VkCommandPool = 0;
        if (fn_createCommandPool(device, &pool_ci, null, &command_pool) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        errdefer fn_destroyCommandPool(device, command_pool, null);

        const fn_createSemaphore = try loadDeviceFn(PFN_vkCreateSemaphore, fn_gdpa, device, "vkCreateSemaphore");
        const fn_destroySemaphore = try loadDeviceFn(PFN_vkDestroySemaphore, fn_gdpa, device, "vkDestroySemaphore");
        const sem_type_ci: VkSemaphoreTypeCreateInfo = .{
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
            .initialValue = 0,
        };
        const sem_ci: VkSemaphoreCreateInfo = .{ .pNext = &sem_type_ci };
        var timeline_sem: VkSemaphore = 0;
        if (fn_createSemaphore(device, &sem_ci, null, &timeline_sem) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        errdefer fn_destroySemaphore(device, timeline_sem, null);

        return .{
            .allocator = allocator,
            .lib = lib,
            .get_instance_proc_addr = gipa,
            .get_device_proc_addr = fn_gdpa,
            .instance = instance,
            .physical_device = picked.phys,
            .device = device,
            .queue = queue,
            .queue_family_index = picked.queue_family,
            .command_pool = command_pool,
            .timeline_sem = timeline_sem,
            .info = picked.info,
            .caps = picked.caps,
            .mem_props = mem_props,
            .fn_destroyInstance = fn_destroyInstance,
            .fn_destroyDevice = fn_destroyDevice,
            .fn_deviceWaitIdle = try loadDeviceFn(PFN_vkDeviceWaitIdle, fn_gdpa, device, "vkDeviceWaitIdle"),
            .fn_createBuffer = try loadDeviceFn(PFN_vkCreateBuffer, fn_gdpa, device, "vkCreateBuffer"),
            .fn_destroyBuffer = try loadDeviceFn(PFN_vkDestroyBuffer, fn_gdpa, device, "vkDestroyBuffer"),
            .fn_getBufferMemoryRequirements = try loadDeviceFn(PFN_vkGetBufferMemoryRequirements, fn_gdpa, device, "vkGetBufferMemoryRequirements"),
            .fn_allocateMemory = try loadDeviceFn(PFN_vkAllocateMemory, fn_gdpa, device, "vkAllocateMemory"),
            .fn_freeMemory = try loadDeviceFn(PFN_vkFreeMemory, fn_gdpa, device, "vkFreeMemory"),
            .fn_bindBufferMemory = try loadDeviceFn(PFN_vkBindBufferMemory, fn_gdpa, device, "vkBindBufferMemory"),
            .fn_mapMemory = try loadDeviceFn(PFN_vkMapMemory, fn_gdpa, device, "vkMapMemory"),
            .fn_unmapMemory = try loadDeviceFn(PFN_vkUnmapMemory, fn_gdpa, device, "vkUnmapMemory"),
            .fn_getBufferDeviceAddress = try loadDeviceFn(PFN_vkGetBufferDeviceAddress, fn_gdpa, device, "vkGetBufferDeviceAddress"),
            .fn_getPhysicalDeviceExternalBufferProperties = fn_getExtBufProps,
            .fn_getMemoryHostPointerPropertiesEXT = fn_getHostPtrProps,
            .fn_createSemaphore = fn_createSemaphore,
            .fn_destroySemaphore = fn_destroySemaphore,
            .fn_getSemaphoreCounterValue = try loadDeviceFn(PFN_vkGetSemaphoreCounterValue, fn_gdpa, device, "vkGetSemaphoreCounterValue"),
            .fn_waitSemaphores = try loadDeviceFn(PFN_vkWaitSemaphores, fn_gdpa, device, "vkWaitSemaphores"),
            .fn_createCommandPool = fn_createCommandPool,
            .fn_destroyCommandPool = fn_destroyCommandPool,
            .fn_allocateCommandBuffers = try loadDeviceFn(PFN_vkAllocateCommandBuffers, fn_gdpa, device, "vkAllocateCommandBuffers"),
            .fn_resetCommandBuffer = try loadDeviceFn(PFN_vkResetCommandBuffer, fn_gdpa, device, "vkResetCommandBuffer"),
            .fn_beginCommandBuffer = try loadDeviceFn(PFN_vkBeginCommandBuffer, fn_gdpa, device, "vkBeginCommandBuffer"),
            .fn_endCommandBuffer = try loadDeviceFn(PFN_vkEndCommandBuffer, fn_gdpa, device, "vkEndCommandBuffer"),
            .fn_queueSubmit = try loadDeviceFn(PFN_vkQueueSubmit, fn_gdpa, device, "vkQueueSubmit"),
            .fn_createShaderModule = try loadDeviceFn(PFN_vkCreateShaderModule, fn_gdpa, device, "vkCreateShaderModule"),
            .fn_destroyShaderModule = try loadDeviceFn(PFN_vkDestroyShaderModule, fn_gdpa, device, "vkDestroyShaderModule"),
            .fn_createPipelineLayout = try loadDeviceFn(PFN_vkCreatePipelineLayout, fn_gdpa, device, "vkCreatePipelineLayout"),
            .fn_destroyPipelineLayout = try loadDeviceFn(PFN_vkDestroyPipelineLayout, fn_gdpa, device, "vkDestroyPipelineLayout"),
            .fn_createComputePipelines = try loadDeviceFn(PFN_vkCreateComputePipelines, fn_gdpa, device, "vkCreateComputePipelines"),
            .fn_destroyPipeline = try loadDeviceFn(PFN_vkDestroyPipeline, fn_gdpa, device, "vkDestroyPipeline"),
            .fn_cmdBindPipeline = try loadDeviceFn(PFN_vkCmdBindPipeline, fn_gdpa, device, "vkCmdBindPipeline"),
            .fn_cmdPushConstants = try loadDeviceFn(PFN_vkCmdPushConstants, fn_gdpa, device, "vkCmdPushConstants"),
            .fn_cmdDispatch = try loadDeviceFn(PFN_vkCmdDispatch, fn_gdpa, device, "vkCmdDispatch"),
            .fn_cmdPipelineBarrier = try loadDeviceFn(PFN_vkCmdPipelineBarrier, fn_gdpa, device, "vkCmdPipelineBarrier"),
            .fn_cmdCopyBuffer = try loadDeviceFn(PFN_vkCmdCopyBuffer, fn_gdpa, device, "vkCmdCopyBuffer"),
        };
    }

    /// Waits for queued work to finish and destroys all Vulkan objects and tables.
    pub fn deinit(self: *VulkanDevice) void {
        _ = self.fn_deviceWaitIdle(self.device);

        for (self.pipelines.items) |*entry| {
            if (entry.alive) {
                self.fn_destroyPipeline(self.device, entry.pipeline, null);
                self.fn_destroyPipelineLayout(self.device, entry.layout, null);
                entry.alive = false;
            }
        }
        self.pipelines.deinit(self.allocator);

        for (self.buffers.items) |*entry| {
            if (entry.alive) {
                if (entry.mapped != null and !entry.is_host_imported) {
                    self.fn_unmapMemory(self.device, entry.memory);
                }
                self.fn_destroyBuffer(self.device, entry.buffer, null);
                self.fn_freeMemory(self.device, entry.memory, null);
                entry.alive = false;
                entry.is_host_imported = false;
            }
        }
        self.buffers.deinit(self.allocator);
        self.free_cmds.deinit(self.allocator);
        self.pending_cmds.deinit(self.allocator);

        self.fn_destroySemaphore(self.device, self.timeline_sem, null);
        self.fn_destroyCommandPool(self.device, self.command_pool, null);
        self.fn_destroyDevice(self.device, null);
        self.fn_destroyInstance(self.instance, null);
        self.lib.close();
        self.* = undefined;
    }

    /// Returns static device metadata and Vulkan limits.
    pub fn deviceInfo(self: *const VulkanDevice) DeviceInfo {
        return self.info;
    }

    /// Returns hardware capabilities derived from `VkPhysicalDeviceProperties`/`Limits`.
    ///
    /// Note: Vulkan 1.2 core does not expose SM/CU count or register-file size without
    /// vendor extensions, so `cu_count` uses a conservative device-class estimate and
    /// AMD (`0x1002`) selects subgroup width `64` so workgroup multiples stay valid on
    /// both Wave64 (Vega/GCN/CDNA) and Wave32 (RDNA).
    pub fn deviceCaps(self: *const VulkanDevice) schedule.DeviceCaps {
        return self.caps;
    }

    /// Allocates a device-addressable `VkBuffer` and returns its 64-bit GPU address.
    ///
    /// Rejects non-power-of-two alignments, alignments not honored by the returned
    /// device/mapped pointers, and non-coherent host-visible mappings.
    pub fn allocBufferBytes(
        self: *VulkanDevice,
        byte_size: usize,
        min_align: usize,
        usage: BufferUsage,
    ) !RawBuffer {
        assert(byte_size > 0);
        if (min_align == 0 or !std.math.isPowerOfTwo(min_align)) {
            return error.UnsupportedAlignment;
        }
        if (usage.host_visible and !usage.host_coherent) {
            return error.UnsupportedNonCoherentMapping;
        }

        var vk_usage: VkFlags = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (usage.storage) vk_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (usage.transfer_src) vk_usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (usage.transfer_dst) vk_usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        const buf_ci: VkBufferCreateInfo = .{
            .size = byte_size,
            .usage = vk_usage,
        };
        var buffer: VkBuffer = 0;
        if (self.fn_createBuffer(self.device, &buf_ci, null, &buffer) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        errdefer self.fn_destroyBuffer(self.device, buffer, null);

        var reqs: VkMemoryRequirements = undefined;
        self.fn_getBufferMemoryRequirements(self.device, buffer, &reqs);

        const mem_type_idx = try self.selectMemoryType(reqs.memoryTypeBits, usage);
        const alloc_flags: VkMemoryAllocateFlagsInfo = .{
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info: VkMemoryAllocateInfo = .{
            .pNext = &alloc_flags,
            .allocationSize = reqs.size,
            .memoryTypeIndex = mem_type_idx,
        };
        var memory: VkDeviceMemory = 0;
        const alloc_res = self.fn_allocateMemory(self.device, &alloc_info, null, &memory);
        if (alloc_res != VK_SUCCESS) {
            return if (alloc_res == VK_ERROR_OUT_OF_DEVICE_MEMORY)
                error.VulkanOutOfDeviceMemory
            else
                error.VulkanCallFailed;
        }
        errdefer self.fn_freeMemory(self.device, memory, null);

        if (self.fn_bindBufferMemory(self.device, buffer, memory, 0) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        const bda_info: VkBufferDeviceAddressInfo = .{ .buffer = buffer };
        const device_addr = self.fn_getBufferDeviceAddress(self.device, &bda_info);
        assert(device_addr != 0);
        if (device_addr % min_align != 0) return error.UnsupportedAlignment;

        var mapped_ptr: ?[*]u8 = null;
        if (usage.host_visible) {
            var raw_ptr: ?*anyopaque = null;
            if (self.fn_mapMemory(self.device, memory, 0, VK_WHOLE_SIZE, 0, &raw_ptr) != VK_SUCCESS) {
                return error.VulkanCallFailed;
            }
            mapped_ptr = @ptrCast(raw_ptr.?);
        }
        errdefer if (mapped_ptr != null) self.fn_unmapMemory(self.device, memory);
        if (mapped_ptr) |p| {
            if (@intFromPtr(p) % min_align != 0) return error.UnsupportedAlignment;
        }

        const slot_idx = try self.insertBufferEntry(.{
            .buffer = buffer,
            .memory = memory,
            .device_addr = device_addr,
            .byte_size = byte_size,
            .mapped = mapped_ptr,
            .alive = true,
            .transfer_src = usage.transfer_src,
            .transfer_dst = usage.transfer_dst,
        });
        const entry = &self.buffers.items[slot_idx];
        const handle = (@as(u64, entry.generation) << 32) | @as(u64, slot_idx);

        return .{
            .handle = handle,
            .device_addr = device_addr,
            .mapped = if (mapped_ptr) |p| p[0..byte_size] else null,
        };
    }

    /// Imports caller-owned, page-aligned cached host RAM via `VK_EXT_external_memory_host`
    /// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT`) and returns its 64-bit
    /// GPU device address without staging copies or write-combining mapping penalties.
    ///
    /// Both the pointer address and byte length must be multiples of
    /// `info.min_host_import_align`, and `usage` must set both `host_visible` and
    /// `host_coherent`. Ownership of `host_slice` stays with the caller;
    /// `BufferEntry.is_host_imported` prevents `freeBufferHandle` and `deinit` from
    /// calling `vkUnmapMemory` on the imported handle.
    ///
    /// Performance caveat: on Linux AMD RADV with `bufferDeviceAddress`, every live
    /// imported `USERPTR` buffer is re-validated on every `vkQueueSubmit` (~8.8 ms/GiB
    /// measured on Renoir: 124.7 ms for an empty barrier submit with 14.22 GiB live).
    pub fn importHostBufferBytes(
        self: *VulkanDevice,
        host_slice: []u8,
        min_dev_align: usize,
        usage: BufferUsage,
    ) !RawBuffer {
        assert(host_slice.len > 0);
        if (!usage.host_visible) return error.UnsupportedHostImportUsage;
        if (!usage.host_coherent) return error.UnsupportedNonCoherentMapping;
        if (min_dev_align == 0 or !std.math.isPowerOfTwo(min_dev_align)) {
            return error.UnsupportedAlignment;
        }
        const fn_getHostPtrProps = self.fn_getMemoryHostPointerPropertiesEXT orelse
            return error.ExternalMemoryHostUnavailable;
        const min_align = self.info.min_host_import_align;
        if (!self.info.has_external_memory_host or min_align == 0 or !std.math.isPowerOfTwo(min_align)) {
            return error.ExternalMemoryHostUnavailable;
        }
        const host_addr = @intFromPtr(host_slice.ptr);
        const slice_len: u64 = @intCast(host_slice.len);
        if (host_addr == 0 or host_addr % min_align != 0 or slice_len % min_align != 0) {
            return error.UnsupportedAlignment;
        }

        var vk_usage: VkFlags = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (usage.storage) vk_usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (usage.transfer_src) vk_usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (usage.transfer_dst) vk_usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        if (self.fn_getPhysicalDeviceExternalBufferProperties) |fn_getExtBufProps| {
            const query: VkPhysicalDeviceExternalBufferInfo = .{
                .usage = vk_usage,
                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            };
            var ext_props: VkExternalBufferProperties = .{};
            fn_getExtBufProps(self.physical_device, &query, &ext_props);
            if ((ext_props.externalMemoryProperties.externalMemoryFeatures &
                VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0)
            {
                return error.ExternalMemoryHostUnavailable;
            }
        }

        var buffer: VkBuffer = 0;
        var memory: VkDeviceMemory = 0;
        errdefer {
            // Destroy the buffer before freeing its backing handle to match deinit/freeBufferHandle order.
            if (buffer != 0) self.fn_destroyBuffer(self.device, buffer, null);
            if (memory != 0) self.fn_freeMemory(self.device, memory, null);
        }

        const ext_buf_ci: VkExternalMemoryBufferCreateInfo = .{
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        };
        const buf_ci: VkBufferCreateInfo = .{
            .pNext = &ext_buf_ci,
            .size = slice_len,
            .usage = vk_usage,
        };
        if (self.fn_createBuffer(self.device, &buf_ci, null, &buffer) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        var reqs: VkMemoryRequirements = undefined;
        self.fn_getBufferMemoryRequirements(self.device, buffer, &reqs);
        // Never import past the end of `host_slice`; `slice_len` is already a multiple
        // of `min_align`, so `reqs.size <= slice_len` guarantees `alloc_size <= slice_len`.
        if (reqs.size > slice_len) return error.UnsupportedAlignment;
        const alloc_size = std.mem.alignForward(u64, reqs.size, min_align);

        var host_props: VkMemoryHostPointerPropertiesEXT = .{};
        const props_res = fn_getHostPtrProps(
            self.device,
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            host_slice.ptr,
            &host_props,
        );
        if (props_res != VK_SUCCESS) return mapVkAllocError(props_res);

        const compatible_bits = reqs.memoryTypeBits & host_props.memoryTypeBits;
        if (compatible_bits == 0) return error.VulkanNoMemoryType;
        const mem_type_idx = try self.selectImportMemoryType(compatible_bits);

        const import_info: VkImportMemoryHostPointerInfoEXT = .{
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            .pHostPointer = @ptrCast(host_slice.ptr),
        };
        const alloc_flags: VkMemoryAllocateFlagsInfo = .{
            .pNext = &import_info,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info: VkMemoryAllocateInfo = .{
            .pNext = &alloc_flags,
            .allocationSize = alloc_size,
            .memoryTypeIndex = mem_type_idx,
        };
        const alloc_res = self.fn_allocateMemory(self.device, &alloc_info, null, &memory);
        if (alloc_res != VK_SUCCESS) return mapVkAllocError(alloc_res);

        if (self.fn_bindBufferMemory(self.device, buffer, memory, 0) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        const bda_info: VkBufferDeviceAddressInfo = .{ .buffer = buffer };
        const device_addr = self.fn_getBufferDeviceAddress(self.device, &bda_info);
        if (device_addr == 0) return error.VulkanCallFailed;
        if (device_addr % min_dev_align != 0) return error.UnsupportedAlignment;

        const slot_idx = try self.insertBufferEntry(.{
            .buffer = buffer,
            .memory = memory,
            .device_addr = device_addr,
            .byte_size = host_slice.len,
            .mapped = null, // Caller owns host memory; never call vkUnmapMemory.
            .alive = true,
            .is_host_imported = true,
            .transfer_src = usage.transfer_src,
            .transfer_dst = usage.transfer_dst,
        });
        const entry = &self.buffers.items[slot_idx];
        const handle = (@as(u64, entry.generation) << 32) | @as(u64, slot_idx);

        return .{
            .handle = handle,
            .device_addr = device_addr,
            .mapped = host_slice,
        };
    }

    /// Unmaps (unless host-imported), destroys, and recycles a buffer slot identified
    /// by its generational handle.
    ///
    /// Caller contract: every submitted timeline ticket referencing this buffer must
    /// have completed before calling `freeBufferHandle`. When a slot's generation
    /// reaches `maxInt(u32)`, it is permanently retired (`generation = 0`) to prevent ABA.
    pub fn freeBufferHandle(self: *VulkanDevice, handle: u64) void {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (gen == 0 or idx >= self.buffers.items.len) return;

        const entry = &self.buffers.items[idx];
        if (!entry.alive or entry.generation != gen) return;

        if (entry.mapped != null and !entry.is_host_imported) {
            self.fn_unmapMemory(self.device, entry.memory);
        }
        self.fn_destroyBuffer(self.device, entry.buffer, null);
        self.fn_freeMemory(self.device, entry.memory, null);
        entry.buffer = 0;
        entry.memory = 0;
        entry.device_addr = 0;
        entry.byte_size = 0;
        entry.mapped = null;
        entry.is_host_imported = false;
        entry.transfer_src = false;
        entry.transfer_dst = false;
        entry.alive = false;
        entry.generation = if (entry.generation == std.math.maxInt(u32))
            0
        else
            entry.generation + 1;
    }

    /// Compiles a descriptor-free compute pipeline with a single push-constant block.
    ///
    /// The temporary `VkShaderModule` is destroyed immediately after pipeline creation
    /// because Vulkan pipelines retain their lowered backend code independently.
    pub fn createComputePipeline(
        self: *VulkanDevice,
        spirv_words: []const u32,
        entry_point: [:0]const u8,
        push_const_size: u32,
    ) !u64 {
        if (spirv_words.len == 0) return error.VulkanCallFailed;
        if (push_const_size > self.info.max_push_constant_size or push_const_size > 128) {
            return error.InvalidPushConstantSize;
        }
        if (push_const_size % 4 != 0) return error.InvalidPushConstantSize;

        const mod_ci: VkShaderModuleCreateInfo = .{
            .codeSize = spirv_words.len * @sizeOf(u32),
            .pCode = spirv_words.ptr,
        };
        var shader_mod: VkShaderModule = 0;
        if (self.fn_createShaderModule(self.device, &mod_ci, null, &shader_mod) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        defer self.fn_destroyShaderModule(self.device, shader_mod, null);

        const push_range: VkPushConstantRange = .{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = push_const_size,
        };
        const layout_ci: VkPipelineLayoutCreateInfo = .{
            .setLayoutCount = 0,
            .pSetLayouts = null,
            .pushConstantRangeCount = if (push_const_size > 0) 1 else 0,
            .pPushConstantRanges = if (push_const_size > 0) @ptrCast(&push_range) else null,
        };
        var layout: VkPipelineLayout = 0;
        if (self.fn_createPipelineLayout(self.device, &layout_ci, null, &layout) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        errdefer self.fn_destroyPipelineLayout(self.device, layout, null);

        const pipe_ci: VkComputePipelineCreateInfo = .{
            .stage = .{
                .module = shader_mod,
                .pName = entry_point.ptr,
            },
            .layout = layout,
        };
        var pipeline: VkPipeline = 0;
        if (self.fn_createComputePipelines(
            self.device,
            0,
            1,
            @ptrCast(&pipe_ci),
            null,
            @ptrCast(&pipeline),
        ) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        errdefer self.fn_destroyPipeline(self.device, pipeline, null);

        const slot_idx = try self.insertPipelineEntry(.{
            .pipeline = pipeline,
            .layout = layout,
            .push_const_size = push_const_size,
            .alive = true,
        });
        const entry = &self.pipelines.items[slot_idx];
        return (@as(u64, entry.generation) << 32) | @as(u64, slot_idx);
    }

    /// Destroys a compute pipeline and its layout.
    ///
    /// Caller contract: every submitted timeline ticket referencing this pipeline must
    /// have completed before calling `destroyPipeline`. Exhausted generations are
    /// permanently retired (`generation = 0`) to prevent ABA handle reuse.
    pub fn destroyPipeline(self: *VulkanDevice, handle: u64) void {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (gen == 0 or idx >= self.pipelines.items.len) return;

        const entry = &self.pipelines.items[idx];
        if (!entry.alive or entry.generation != gen) return;

        self.fn_destroyPipeline(self.device, entry.pipeline, null);
        self.fn_destroyPipelineLayout(self.device, entry.layout, null);
        entry.pipeline = 0;
        entry.layout = 0;
        entry.push_const_size = 0;
        entry.alive = false;
        entry.generation = if (entry.generation == std.math.maxInt(u32))
            0
        else
            entry.generation + 1;
    }

    /// Acquires (reusing completed buffers when available) and begins a primary command buffer.
    pub fn beginCmd(self: *VulkanDevice) !CmdBuf {
        const vk_cmd = if (self.free_cmds.pop()) |reused| blk: {
            if (self.fn_resetCommandBuffer(reused, 0) != VK_SUCCESS) {
                // We just popped from free_cmds, so spare capacity exists to return it safely.
                self.free_cmds.appendAssumeCapacity(reused);
                return error.VulkanCallFailed;
            }
            break :blk reused;
        } else blk: {
            const alloc_info: VkCommandBufferAllocateInfo = .{
                .commandPool = self.command_pool,
                .commandBufferCount = 1,
            };
            var cmd_buf: VkCommandBuffer = undefined;
            if (self.fn_allocateCommandBuffers(self.device, &alloc_info, @ptrCast(&cmd_buf)) != VK_SUCCESS) {
                return error.VulkanCallFailed;
            }
            break :blk cmd_buf;
        };

        const begin_info: VkCommandBufferBeginInfo = .{
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (self.fn_beginCommandBuffer(vk_cmd, &begin_info) != VK_SUCCESS) {
            self.free_cmds.append(self.allocator, vk_cmd) catch {};
            return error.VulkanCallFailed;
        }

        return .{
            .vk_cmd = vk_cmd,
            .owner = self,
        };
    }

    /// Ends recording on `cmd`.
    pub fn endCmd(self: *VulkanDevice, cmd: *CmdBuf) !void {
        if (cmd.owner != self) return error.CommandBufferOwnerMismatch;
        if (cmd.submitted) return error.CommandBufferAlreadySubmitted;
        if (cmd.ended) return error.CommandBufferAlreadyEnded;
        if (self.fn_endCommandBuffer(cmd.vk_cmd) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        cmd.ended = true;
    }

    /// Submits `cmd` signaling the next monotonic timeline semaphore value.
    pub fn submit(self: *VulkanDevice, cmd: *CmdBuf) !TimelineTicket {
        if (cmd.owner != self) return error.CommandBufferOwnerMismatch;
        if (cmd.submitted) return error.CommandBufferAlreadySubmitted;
        if (!cmd.ended) return error.CommandBufferNotEnded;
        // Reserve tracking slot before queue submission so OOM cannot leave an
        // in-flight command buffer untracked or prematurely recycled.
        try self.pending_cmds.ensureUnusedCapacity(self.allocator, 1);

        const signal_val = self.next_timeline + 1;
        const timeline_info: VkTimelineSemaphoreSubmitInfo = .{
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = @ptrCast(&signal_val),
        };
        const submit_info: VkSubmitInfo = .{
            .pNext = &timeline_info,
            .commandBufferCount = 1,
            .pCommandBuffers = @ptrCast(&cmd.vk_cmd),
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = @ptrCast(&self.timeline_sem),
        };
        if (self.fn_queueSubmit(self.queue, 1, @ptrCast(&submit_info), 0) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }

        self.next_timeline = signal_val;
        cmd.submitted = true;
        self.pending_cmds.appendAssumeCapacity(.{
            .cmd_buf = cmd.vk_cmd,
            .timeline_value = signal_val,
        });
        return .{ .value = signal_val };
    }

    /// Non-blocking timeline counter query; recycles completed command buffers.
    pub fn pollTimeline(self: *VulkanDevice, ticket: TimelineTicket) !bool {
        if (ticket.value == 0) return true;
        var current: u64 = 0;
        if (self.fn_getSemaphoreCounterValue(self.device, self.timeline_sem, &current) != VK_SUCCESS) {
            return error.VulkanCallFailed;
        }
        self.recycleCompletedCmds(current);
        return current >= ticket.value;
    }

    /// Blocks until the device timeline semaphore reaches `ticket.value`.
    pub fn awaitTimeline(self: *VulkanDevice, ticket: TimelineTicket) !void {
        if (ticket.value == 0) return;
        if (ticket.value > self.next_timeline) return error.InvalidTimelineTicket;
        const wait_info: VkSemaphoreWaitInfo = .{
            .semaphoreCount = 1,
            .pSemaphores = @ptrCast(&self.timeline_sem),
            .pValues = @ptrCast(&ticket.value),
        };
        const res = self.fn_waitSemaphores(self.device, &wait_info, std.math.maxInt(u64));
        if (res != VK_SUCCESS) return error.VulkanCallFailed;
        self.recycleCompletedCmds(ticket.value);
    }

    fn recycleCompletedCmds(self: *VulkanDevice, completed_value: u64) void {
        var i: usize = 0;
        while (i < self.pending_cmds.items.len) {
            const pending = self.pending_cmds.items[i];
            if (pending.timeline_value <= completed_value) {
                // Reserve free-list space before removing so OOM leaves the entry
                // tracked for a later poll rather than leaking the handle.
                self.free_cmds.ensureUnusedCapacity(self.allocator, 1) catch return;
                self.free_cmds.appendAssumeCapacity(pending.cmd_buf);
                _ = self.pending_cmds.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    fn insertBufferEntry(self: *VulkanDevice, entry: BufferEntry) !u32 {
        for (self.buffers.items, 0..) |*slot, i| {
            if (!slot.alive and slot.generation != 0) {
                const gen = slot.generation;
                slot.* = entry;
                slot.generation = gen;
                return @intCast(i);
            }
        }
        const idx: u32 = @intCast(self.buffers.items.len);
        try self.buffers.append(self.allocator, entry);
        return idx;
    }

    fn insertPipelineEntry(self: *VulkanDevice, entry: PipelineEntry) !u32 {
        for (self.pipelines.items, 0..) |*slot, i| {
            if (!slot.alive and slot.generation != 0) {
                const gen = slot.generation;
                slot.* = entry;
                slot.generation = gen;
                return @intCast(i);
            }
        }
        const idx: u32 = @intCast(self.pipelines.items.len);
        try self.pipelines.append(self.allocator, entry);
        return idx;
    }

    fn lookupPipeline(self: *const VulkanDevice, handle: u64) VulkanError!*const PipelineEntry {
        const idx: usize = @intCast(handle & 0xffff_ffff);
        const gen: u32 = @intCast(handle >> 32);
        if (idx >= self.pipelines.items.len) return error.InvalidPipelineHandle;
        const entry = &self.pipelines.items[idx];
        if (!entry.alive or entry.generation != gen) return error.InvalidPipelineHandle;
        return entry;
    }

    const ResolvedBuffer = struct {
        buffer: VkBuffer,
        offset: u64,
        transfer_src: bool,
        transfer_dst: bool,
    };

    fn resolveBufferRange(
        self: *const VulkanDevice,
        addr: u64,
        byte_len: usize,
    ) VulkanError!ResolvedBuffer {
        if (addr == 0) return error.GpuOutOfBounds;
        const end_addr = std.math.add(u64, addr, @intCast(byte_len)) catch {
            return error.GpuOutOfBounds;
        };
        for (self.buffers.items) |*entry| {
            if (!entry.alive) continue;
            const entry_end = entry.device_addr + @as(u64, @intCast(entry.byte_size));
            if (addr >= entry.device_addr and end_addr <= entry_end) {
                return .{
                    .buffer = entry.buffer,
                    .offset = addr - entry.device_addr,
                    .transfer_src = entry.transfer_src,
                    .transfer_dst = entry.transfer_dst,
                };
            }
        }
        return error.GpuOutOfBounds;
    }

    fn selectMemoryType(
        self: *const VulkanDevice,
        type_bits: u32,
        usage: BufferUsage,
    ) VulkanError!u32 {
        // On integrated GPUs (e.g., AMD RADV Renoir) and ReBAR discrete GPUs,
        // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT avoids staging copies, but is
        // typically write-combining (uncached CPU reads). Callers that read heavily
        // from both CPU and GPU can set `host_cached = true` to prefer HOST_CACHED
        // unified RAM (GTT on APUs).
        const candidates: [3]VkFlags = if (usage.host_visible)
            if (usage.host_coherent)
                if (usage.host_cached) .{
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                } else .{
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                }
            else .{
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            }
        else
            .{
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                0,
                0,
            };

        for (candidates) |req_flags| {
            var i: u32 = 0;
            while (i < self.mem_props.memoryTypeCount) : (i += 1) {
                const mask = @as(u32, 1) << @intCast(i);
                if ((type_bits & mask) == 0) continue;
                const flags = self.mem_props.memoryTypes[i].propertyFlags;
                if ((flags & req_flags) == req_flags) return i;
            }
        }
        return error.VulkanNoMemoryType;
    }

    /// Selects a strictly `HOST_VISIBLE | HOST_COHERENT` memory type for
    /// `VK_EXT_external_memory_host`, preferring `HOST_CACHED` (+ `DEVICE_LOCAL`).
    fn selectImportMemoryType(
        self: *const VulkanDevice,
        compatible_bits: u32,
    ) VulkanError!u32 {
        const count = @min(self.mem_props.memoryTypeCount, @as(u32, VK_MAX_MEMORY_TYPES));
        var flags: [VK_MAX_MEMORY_TYPES]VkFlags = undefined;
        for (0..count) |i| {
            flags[i] = self.mem_props.memoryTypes[i].propertyFlags;
        }
        return selectImportMemoryTypeFlags(flags[0..count], compatible_bits);
    }
};

/// Chooses the best compatible `HOST_VISIBLE | HOST_COHERENT` memory type index
/// from flat `propertyFlags`, skipping AMD `DEVICE_UNCACHED_BIT_AMD` types on the
/// first pass and never selecting non-`HOST_VISIBLE` or non-coherent types.
pub fn selectImportMemoryTypeFlags(
    type_flags: []const u32,
    compatible_bits: u32,
) VulkanError!u32 {
    const candidates = [_]VkFlags{
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    const count = @min(type_flags.len, VK_MAX_MEMORY_TYPES);
    for ([_]bool{ true, false }) |skip_amd_uncached| {
        for (candidates) |req_flags| {
            var i: u32 = 0;
            while (i < count) : (i += 1) {
                const mask = @as(u32, 1) << @intCast(i);
                if ((compatible_bits & mask) == 0) continue;
                const flags = type_flags[i];
                if (skip_amd_uncached and (flags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) != 0) continue;
                if ((flags & req_flags) == req_flags) return i;
            }
        }
    }
    return error.VulkanNoMemoryType;
}

/// Maps Vulkan memory/external-handle allocation error codes into `VulkanError`.
fn mapVkAllocError(res: VkResult) VulkanError {
    return switch (res) {
        VK_ERROR_OUT_OF_HOST_MEMORY => error.OutOfMemory,
        VK_ERROR_OUT_OF_DEVICE_MEMORY => error.VulkanOutOfDeviceMemory,
        VK_ERROR_INVALID_EXTERNAL_HANDLE => error.InvalidExternalHandle,
        else => error.VulkanCallFailed,
    };
}

const SelectedDevice = struct {
    phys: VkPhysicalDevice,
    queue_family: u32,
    info: DeviceInfo,
    caps: schedule.DeviceCaps,
    score: u32,
};

fn selectPhysicalDevice(
    allocator: std.mem.Allocator,
    devices: []const VkPhysicalDevice,
    prefer_hardware: bool,
    fn_getProps: PFN_vkGetPhysicalDeviceProperties,
    fn_getProps2: ?PFN_vkGetPhysicalDeviceProperties2,
    fn_enumDevExts: ?PFN_vkEnumerateDeviceExtensionProperties,
    fn_getFeats2: PFN_vkGetPhysicalDeviceFeatures2,
    fn_getQueues: PFN_vkGetPhysicalDeviceQueueFamilyProperties,
) !SelectedDevice {
    var best: ?SelectedDevice = null;
    const min_api = makeApiVersion(1, 2, 0);

    for (devices) |phys| {
        var props: VkPhysicalDeviceProperties = undefined;
        fn_getProps(phys, &props);
        if (props.apiVersion < min_api) continue;

        var vk12: VkPhysicalDeviceVulkan12Features = .{};
        var feats2: VkPhysicalDeviceFeatures2 = .{ .pNext = &vk12 };
        fn_getFeats2(phys, &feats2);
        if (feats2.features.shaderInt64 != VK_TRUE) continue;
        if (vk12.bufferDeviceAddress != VK_TRUE) continue;
        if (vk12.timelineSemaphore != VK_TRUE) continue;

        var q_count: u32 = 0;
        fn_getQueues(phys, &q_count, null);
        if (q_count == 0) continue;
        const queues = try allocator.alloc(VkQueueFamilyProperties, q_count);
        defer allocator.free(queues);
        fn_getQueues(phys, &q_count, queues.ptr);

        var chosen_q: ?u32 = null;
        for (queues[0..q_count], 0..) |q, qi| {
            if ((q.queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
            // Prefer a dedicated async-compute queue family when exposed.
            if ((q.queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                chosen_q = @intCast(qi);
                break;
            }
            if (chosen_q == null) chosen_q = @intCast(qi);
        }
        const q_idx = chosen_q orelse continue;

        const dev_type: DeviceType = switch (props.deviceType) {
            1 => .integrated_gpu,
            2 => .discrete_gpu,
            3 => .virtual_gpu,
            4 => .cpu,
            else => .other,
        };
        const score: u32 = if (prefer_hardware) switch (dev_type) {
            .discrete_gpu => 50,
            .integrated_gpu => 40,
            .virtual_gpu => 30,
            .other => 20,
            .cpu => 10,
        } else 10;

        var info: DeviceInfo = .{
            .backend = .vulkan,
            .device_type = dev_type,
            .api_version = props.apiVersion,
            .vendor_id = props.vendorID,
            .device_id = props.deviceID,
            .max_push_constant_size = @min(props.limits.maxPushConstantsSize, 128),
            .supports_buffer_device_address = true,
            .supports_timeline_semaphore = true,
        };
        const name_slice = std.mem.sliceTo(&props.deviceName, 0);
        const copy_len = @min(name_slice.len, info.name_buf.len);
        @memcpy(info.name_buf[0..copy_len], name_slice[0..copy_len]);
        info.name_len = @intCast(copy_len);

        if (best == null or score > best.?.score) {
            if (fn_getProps2 != null and fn_enumDevExts != null) {
                const has_host_ext = try hasDeviceExtension(
                    allocator,
                    phys,
                    fn_enumDevExts.?,
                    VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
                );
                if (has_host_ext) {
                    var host_props: VkPhysicalDeviceExternalMemoryHostPropertiesEXT = .{};
                    var props2: VkPhysicalDeviceProperties2 = .{ .pNext = &host_props };
                    fn_getProps2.?(phys, &props2);
                    const min_align = host_props.minImportedHostPointerAlignment;
                    if (min_align > 0 and std.math.isPowerOfTwo(min_align)) {
                        info.has_external_memory_host = true;
                        info.min_host_import_align = min_align;
                    }
                }
            }
            best = .{
                .phys = phys,
                .queue_family = q_idx,
                .info = info,
                .caps = deriveVulkanCaps(props, dev_type),
                .score = score,
            };
        }
    }

    return best orelse error.VulkanNoSuitableDevice;
}

/// Converts Vulkan 1.2 physical device properties and limits into `schedule.DeviceCaps`.
fn deriveVulkanCaps(props: VkPhysicalDeviceProperties, dev_type: DeviceType) schedule.DeviceCaps {
    // 0x1002 = AMD (Wave64 on Vega/GCN/CDNA, safe superset of Wave32 on RDNA);
    // 0x10de = NVIDIA (warp32), 0x106b = Apple (simd32).
    const subgroup_size: u32 = if (props.vendorID == 0x1002) 64 else 32;
    const cu_est: u32 = switch (dev_type) {
        .discrete_gpu => 32,
        .integrated_gpu => 8,
        .virtual_gpu => 4,
        .cpu => 4,
        .other => 4,
    };
    const l2_est: u32 = switch (dev_type) {
        .discrete_gpu => 16 * 1024 * 1024,
        .integrated_gpu => 1024 * 1024,
        else => 256 * 1024,
    };
    const memory_topology: schedule.MemoryTopology = switch (dev_type) {
        .discrete_gpu => .discrete_pcie,
        .integrated_gpu, .virtual_gpu, .cpu, .other => .unified_shared_bus,
    };
    const memory_domain_id: u16 = switch (dev_type) {
        .discrete_gpu => 1,
        .integrated_gpu, .virtual_gpu, .cpu, .other => 0,
    };
    return .{
        .backend = .vulkan,
        .arch_id = props.deviceID,
        .subgroup_size = subgroup_size,
        .cu_count = cu_est,
        .max_shared_mem_per_wg = props.limits.maxComputeSharedMemorySize,
        .max_threads_per_wg = @min(props.limits.maxComputeWorkGroupInvocations, props.limits.maxComputeWorkGroupSize[0]),
        .regs_per_cu = 65536,
        .l2_cache_bytes = l2_est,
        .matrix_unit = .none,
        .memory_topology = memory_topology,
        .memory_domain_id = memory_domain_id,
    };
}

/// Checks whether a physical device advertises `target_name`, retrying up to 4 times
/// if the extension list grows between count query and enumeration (`VK_INCOMPLETE`).
fn hasDeviceExtension(
    allocator: std.mem.Allocator,
    phys: VkPhysicalDevice,
    fn_enumDevExts: PFN_vkEnumerateDeviceExtensionProperties,
    target_name: []const u8,
) !bool {
    var attempt: u32 = 0;
    while (attempt < 4) : (attempt += 1) {
        var count: u32 = 0;
        if (fn_enumDevExts(phys, null, &count, null) != VK_SUCCESS or count == 0) {
            return false;
        }
        const exts = try allocator.alloc(VkExtensionProperties, count);
        defer allocator.free(exts);
        const res = fn_enumDevExts(phys, null, &count, exts.ptr);
        if (res == VK_INCOMPLETE) continue;
        if (res != VK_SUCCESS) return false;

        const n = @min(@as(usize, count), exts.len);
        for (exts[0..n]) |*ext| {
            if (std.mem.eql(u8, std.mem.sliceTo(&ext.extensionName, 0), target_name)) {
                return true;
            }
        }
        return false;
    }
    return false;
}

const BarrierMasks = struct {
    src_stage: VkFlags,
    dst_stage: VkFlags,
    src_access: VkFlags,
    dst_access: VkFlags,
};

/// Translates a `BarrierScope` to Vulkan pipeline stages and memory access masks.
///
/// `src_access` names only write bits because Vulkan execution dependencies alone
/// order WAR hazards (a read completing before a subsequent write does not require
/// cache flushing). RAW and WAW hazards additionally require making prior writes
/// available (`src_access`) and visible to subsequent reads and writes (`dst_access`).
fn barrierMasks(scope: BarrierScope) BarrierMasks {
    return switch (scope) {
        .compute_to_compute => .{
            .src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .src_access = VK_ACCESS_SHADER_WRITE_BIT,
            .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        },
        .transfer_to_compute => .{
            .src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        },
        .compute_to_transfer => .{
            .src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .src_access = VK_ACCESS_SHADER_WRITE_BIT,
            .dst_access = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        },
        .transfer_to_transfer => .{
            .src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
            .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dst_access = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        },
        .compute_to_host => .{
            .src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .dst_stage = VK_PIPELINE_STAGE_HOST_BIT,
            .src_access = VK_ACCESS_SHADER_WRITE_BIT,
            .dst_access = VK_ACCESS_HOST_READ_BIT,
        },
        .host_to_compute => .{
            .src_stage = VK_PIPELINE_STAGE_HOST_BIT,
            .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            .src_access = VK_ACCESS_HOST_WRITE_BIT,
            .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        },
        .all => .{
            .src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            .dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            .src_access = VK_ACCESS_MEMORY_WRITE_BIT,
            .dst_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        },
    };
}

inline fn makeApiVersion(major: u32, minor: u32, patch: u32) u32 {
    return (major << 22) | (minor << 12) | patch;
}

fn loadInstanceFn(
    comptime T: type,
    gipa: PFN_vkGetInstanceProcAddr,
    instance: ?VkInstance,
    name: [:0]const u8,
) VulkanError!T {
    const raw = gipa(instance, name.ptr) orelse return error.VulkanSymbolMissing;
    return @ptrCast(raw);
}

fn loadDeviceFn(
    comptime T: type,
    gdpa: PFN_vkGetDeviceProcAddr,
    device: VkDevice,
    name: [:0]const u8,
) VulkanError!T {
    const raw = gdpa(device, name.ptr) orelse return error.VulkanSymbolMissing;
    return @ptrCast(raw);
}
