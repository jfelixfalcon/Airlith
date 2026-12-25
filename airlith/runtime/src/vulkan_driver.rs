#![allow(non_snake_case, non_camel_case_types, dead_code)]
//! Zero-SDK Driver-Direct Vulkan 1.3 Compute Backend (`dlopen("libvulkan.so.1")`, v0.5.0).
//!
//! v0.5.0 Universal Model Architecture upgrades:
//!   - Multi-head-dim PagedAttention pipeline table (`HashMap<u32, VkPipeline>`) for Gemma 4 dual `256`+`512`
//!   - Sliding-window attention, attention & final logit softcapping, QK-norm, weightless V-norm, Gemma +1 norm
//!   - Universal NeoX/Proportional/Partial RoPE, GeGLU + SwiGLU (unfused & fused), ElemScale, CopySlice
//!   - Native Mixture-of-Experts (`MoERouter` + `MoEExperts` Q4_G32 & BF16)

use crate::backend::{
    BackendInfo, BatchTokenMeta, CompiledOp, GemvConfig, GpuBackend, GpuBuf, QuantMode, WeightRef,
    MAX_BATCH_SIZE,
};
use crate::spirv_emitter::{
    emit_spv_argmax_stage1, emit_spv_argmax_stage2, emit_spv_bf16_gemm_batched, emit_spv_bf16_gemv,
    emit_spv_copy_slice, emit_spv_elem_act, emit_spv_elem_scale, emit_spv_embed,
    emit_spv_fused_gate_up_swiglu_bf16, emit_spv_fused_gate_up_swiglu_q4,
    emit_spv_fused_res_rmsnorm, emit_spv_gated_act, emit_spv_kv_write, emit_spv_layernorm,
    emit_spv_logit_softcap, emit_spv_moe_down_reduce_bf16, emit_spv_moe_down_reduce_q4,
    emit_spv_moe_gate_up_act_bf16, emit_spv_moe_gate_up_act_q4, emit_spv_moe_router,
    emit_spv_paged_attn, emit_spv_pos_embed_add, emit_spv_q4_gemm_batched, emit_spv_q4_gemv,
    emit_spv_residual_add, emit_spv_rmsnorm, emit_spv_rope, vulkan_gemv_candidates,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::Mutex;
use std::time::Instant;

const ARGMAX_PARTS: u32 = 64;
const MAX_CACHED_CMDS: usize = 64;
const STAGING_BYTES: usize = 64 * 1024 * 1024;
const RESULT_STAGING_OFF: usize = 4096;

type VkResult = i32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandPool = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkFence = u64;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
const VK_QUEUE_COMPUTE_BIT: u32 = 0x00000002;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x01;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x02;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x04;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x01;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x02;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x00000020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x00000800;
const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x00001000;
const VK_ACCESS_SHADER_READ_BIT: u32 = 0x00000020;
const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x00000040;
const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x00000800;
const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x00001000;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x02;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x01;
const VK_WHOLE_SIZE: u64 = u64::MAX;

#[repr(C)] struct VkApplicationInfo { sType: u32, pNext: *const c_void, pApplicationName: *const c_char, applicationVersion: u32, pEngineName: *const c_char, engineVersion: u32, apiVersion: u32 }
#[repr(C)] struct VkInstanceCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, pApplicationInfo: *const VkApplicationInfo, enabledLayerCount: u32, ppEnabledLayerNames: *const *const c_char, enabledExtensionCount: u32, ppEnabledExtensionNames: *const *const c_char }
#[repr(C)] struct VkPhysicalDevicePropertiesPadded { apiVersion: u32, driverVersion: u32, vendorID: u32, deviceID: u32, deviceType: u32, deviceName: [c_char; 256], pipelineCacheUUID: [u8; 16], _pad: [u8; 2048] }
#[repr(C)] #[derive(Clone, Copy)] struct VkQueueFamilyProperties { queueFlags: VkFlags, queueCount: u32, timestampValidBits: u32, minImageTransferGranularity: [u32; 3] }
#[repr(C)] #[derive(Clone, Copy)] struct VkMemoryType { propertyFlags: VkFlags, heapIndex: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct VkMemoryHeap { size: VkDeviceSize, flags: VkFlags, _pad: u32 }
#[repr(C)] struct VkPhysicalDeviceMemoryProperties { memoryTypeCount: u32, memoryTypes: [VkMemoryType; 32], memoryHeapCount: u32, memoryHeaps: [VkMemoryHeap; 16] }
#[repr(C)] struct VkDeviceQueueCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, queueFamilyIndex: u32, queueCount: u32, pQueuePriorities: *const f32 }
#[repr(C)] struct VkDeviceCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, queueCreateInfoCount: u32, pQueueCreateInfos: *const VkDeviceQueueCreateInfo, enabledLayerCount: u32, ppEnabledLayerNames: *const *const c_char, enabledExtensionCount: u32, ppEnabledExtensionNames: *const *const c_char, pEnabledFeatures: *const c_void }
#[repr(C)] struct VkBufferCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, size: VkDeviceSize, usage: VkFlags, sharingMode: u32, queueFamilyIndexCount: u32, pQueueFamilyIndices: *const u32 }
#[repr(C)] struct VkMemoryRequirements { size: VkDeviceSize, alignment: VkDeviceSize, memoryTypeBits: u32 }
#[repr(C)] struct VkMemoryAllocateInfo { sType: u32, pNext: *const c_void, allocationSize: VkDeviceSize, memoryTypeIndex: u32 }
#[repr(C)] struct VkDescriptorSetLayoutBinding { binding: u32, descriptorType: u32, descriptorCount: u32, stageFlags: VkFlags, pImmutableSamplers: *const c_void }
#[repr(C)] struct VkDescriptorSetLayoutCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, bindingCount: u32, pBindings: *const VkDescriptorSetLayoutBinding }
#[repr(C)] struct VkPushConstantRange { stageFlags: VkFlags, offset: u32, size: u32 }
#[repr(C)] struct VkPipelineLayoutCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, setLayoutCount: u32, pSetLayouts: *const VkDescriptorSetLayout, pushConstantRangeCount: u32, pPushConstantRanges: *const VkPushConstantRange }
#[repr(C)] struct VkShaderModuleCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, codeSize: usize, pCode: *const u32 }
#[repr(C)] struct VkPipelineShaderStageCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, stage: VkFlags, module: VkShaderModule, pName: *const c_char, pSpecializationInfo: *const c_void }
#[repr(C)] struct VkComputePipelineCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, stage: VkPipelineShaderStageCreateInfo, layout: VkPipelineLayout, basePipelineHandle: VkPipeline, basePipelineIndex: i32 }
#[repr(C)] struct VkDescriptorPoolSize { typ: u32, descriptorCount: u32 }
#[repr(C)] struct VkDescriptorPoolCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, maxSets: u32, poolSizeCount: u32, pPoolSizes: *const VkDescriptorPoolSize }
#[repr(C)] struct VkDescriptorSetAllocateInfo { sType: u32, pNext: *const c_void, descriptorPool: VkDescriptorPool, descriptorSetCount: u32, pSetLayouts: *const VkDescriptorSetLayout }
#[repr(C)] #[derive(Clone, Copy)] struct VkDescriptorBufferInfo { buffer: VkBuffer, offset: VkDeviceSize, range: VkDeviceSize }
#[repr(C)] struct VkWriteDescriptorSet { sType: u32, pNext: *const c_void, dstSet: VkDescriptorSet, dstBinding: u32, dstArrayElement: u32, descriptorCount: u32, descriptorType: u32, pImageInfo: *const c_void, pBufferInfo: *const VkDescriptorBufferInfo, pTexelBufferView: *const c_void }
#[repr(C)] struct VkCommandPoolCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags, queueFamilyIndex: u32 }
#[repr(C)] struct VkCommandBufferAllocateInfo { sType: u32, pNext: *const c_void, commandPool: VkCommandPool, level: u32, commandBufferCount: u32 }
#[repr(C)] struct VkCommandBufferBeginInfo { sType: u32, pNext: *const c_void, flags: VkFlags, pInheritanceInfo: *const c_void }
#[repr(C)] struct VkBufferCopy { srcOffset: VkDeviceSize, dstOffset: VkDeviceSize, size: VkDeviceSize }
#[repr(C)] struct VkMemoryBarrier { sType: u32, pNext: *const c_void, srcAccessMask: VkFlags, dstAccessMask: VkFlags }
#[repr(C)] struct VkSubmitInfo { sType: u32, pNext: *const c_void, waitSemaphoreCount: u32, pWaitSemaphores: *const u64, pWaitDstStageMask: *const VkFlags, commandBufferCount: u32, pCommandBuffers: *const VkCommandBuffer, signalSemaphoreCount: u32, pSignalSemaphores: *const u64 }
#[repr(C)] struct VkFenceCreateInfo { sType: u32, pNext: *const c_void, flags: VkFlags }

type PfnVkGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
type PfnVkCreateInstance = unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type PfnVkEnumeratePhysicalDevices = unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnVkGetPhysicalDeviceProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDevicePropertiesPadded);
type PfnVkGetPhysicalDeviceQueueFamilyProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnVkGetPhysicalDeviceMemoryProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnVkCreateDevice = unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult;
type PfnVkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnVkCreateBuffer = unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult;
type PfnVkGetBufferMemoryRequirements = unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnVkAllocateMemory = unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult;
type PfnVkBindBufferMemory = unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnVkMapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult;
type PfnVkCreateDescriptorSetLayout = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult;
type PfnVkCreatePipelineLayout = unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult;
type PfnVkCreateShaderModule = unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult;
type PfnVkDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type PfnVkCreateComputePipelines = unsafe extern "C" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult;
type PfnVkCreateDescriptorPool = unsafe extern "C" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult;
type PfnVkAllocateDescriptorSets = unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult;
type PfnVkUpdateDescriptorSets = unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnVkCreateCommandPool = unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult;
type PfnVkAllocateCommandBuffers = unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult;
type PfnVkResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
type PfnVkBeginCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnVkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
type PfnVkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
type PfnVkCmdBindDescriptorSets = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32);
type PfnVkCmdPushConstants = unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type PfnVkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type PfnVkCmdPipelineBarrier = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const c_void, u32, *const c_void);
type PfnVkCmdCopyBuffer = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
type PfnVkCreateFence = unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult;
type PfnVkResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
type PfnVkWaitForFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult;
type PfnVkQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PfnVkDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
type PfnVkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PfnVkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnVkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type PfnVkDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
type PfnVkDestroyDescriptorSetLayout = unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type PfnVkDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
type PfnVkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type PfnVkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type PfnVkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PfnVkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x01;

struct VkFns {
    vkCreateBuffer: PfnVkCreateBuffer,
    vkGetBufferMemoryRequirements: PfnVkGetBufferMemoryRequirements,
    vkAllocateMemory: PfnVkAllocateMemory,
    vkBindBufferMemory: PfnVkBindBufferMemory,
    vkMapMemory: PfnVkMapMemory,
    vkCreateDescriptorSetLayout: PfnVkCreateDescriptorSetLayout,
    vkCreatePipelineLayout: PfnVkCreatePipelineLayout,
    vkCreateShaderModule: PfnVkCreateShaderModule,
    vkDestroyShaderModule: PfnVkDestroyShaderModule,
    vkCreateComputePipelines: PfnVkCreateComputePipelines,
    vkCreateDescriptorPool: PfnVkCreateDescriptorPool,
    vkAllocateDescriptorSets: PfnVkAllocateDescriptorSets,
    vkUpdateDescriptorSets: PfnVkUpdateDescriptorSets,
    vkCreateCommandPool: PfnVkCreateCommandPool,
    vkAllocateCommandBuffers: PfnVkAllocateCommandBuffers,
    vkResetCommandBuffer: PfnVkResetCommandBuffer,
    vkBeginCommandBuffer: PfnVkBeginCommandBuffer,
    vkEndCommandBuffer: PfnVkEndCommandBuffer,
    vkCmdBindPipeline: PfnVkCmdBindPipeline,
    vkCmdBindDescriptorSets: PfnVkCmdBindDescriptorSets,
    vkCmdPushConstants: PfnVkCmdPushConstants,
    vkCmdDispatch: PfnVkCmdDispatch,
    vkCmdPipelineBarrier: PfnVkCmdPipelineBarrier,
    vkCmdCopyBuffer: PfnVkCmdCopyBuffer,
    vkCreateFence: PfnVkCreateFence,
    vkResetFences: PfnVkResetFences,
    vkWaitForFences: PfnVkWaitForFences,
    vkQueueSubmit: PfnVkQueueSubmit,
    vkDeviceWaitIdle: PfnVkDeviceWaitIdle,
    vkDestroyBuffer: PfnVkDestroyBuffer,
    vkFreeMemory: PfnVkFreeMemory,
    vkDestroyPipeline: PfnVkDestroyPipeline,
    vkDestroyPipelineLayout: PfnVkDestroyPipelineLayout,
    vkDestroyDescriptorSetLayout: PfnVkDestroyDescriptorSetLayout,
    vkDestroyDescriptorPool: PfnVkDestroyDescriptorPool,
    vkDestroyCommandPool: PfnVkDestroyCommandPool,
    vkDestroyFence: PfnVkDestroyFence,
    vkDestroyDevice: PfnVkDestroyDevice,
    vkDestroyInstance: PfnVkDestroyInstance,
}

struct BufAlloc { buffer: VkBuffer, memory: VkDeviceMemory, size: usize }

struct VkPipelines {
    embed: VkPipeline,
    pos_embed_add: VkPipeline,
    rmsnorm: VkPipeline,
    layernorm: VkPipeline,
    rope: VkPipeline,
    kv_write: VkPipeline,
    paged_attn: HashMap<u32, VkPipeline>,
    gated_act: VkPipeline,
    elem_act: VkPipeline,
    residual_add: VkPipeline,
    elem_scale: VkPipeline,
    copy_slice: VkPipeline,
    logit_softcap: VkPipeline,
    fused_res_rmsnorm: VkPipeline,
    fused_gus_q4_bt1: VkPipeline,
    fused_gus_q4_bt4: VkPipeline,
    fused_gus_bf16_bt1: VkPipeline,
    fused_gus_bf16_bt4: VkPipeline,
    gemm_q4_bt4: VkPipeline,
    gemm_q4_bt8: VkPipeline,
    gemm_bf16_bt4: VkPipeline,
    gemm_bf16_bt8: VkPipeline,
    moe_router: VkPipeline,
    moe_gu_q4: VkPipeline,
    moe_down_q4: VkPipeline,
    moe_gu_bf16: VkPipeline,
    moe_down_bf16: VkPipeline,
    argmax_stage1: VkPipeline,
    argmax_stage2: VkPipeline,
    bf16_gemv: Vec<(GemvConfig, VkPipeline)>,
    q4_gemv: Vec<(GemvConfig, VkPipeline)>,
}

pub struct VulkanBackend {
    _lib: *mut c_void,
    instance: VkInstance,
    info: BackendInfo,
    device: VkDevice,
    queue: VkQueue,
    mem_props: VkPhysicalDeviceMemoryProperties,
    total_vram_bytes: u64,
    allocated_bytes: usize,
    fns: VkFns,
    ds_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
    ds_pool: VkDescriptorPool,
    ds_cache: Mutex<HashMap<[VkBuffer; 6], VkDescriptorSet>>,
    cmd_pool: VkCommandPool,
    util_cmd: VkCommandBuffer,
    dynamic_cmd: VkCommandBuffer,
    cmd_cache: HashMap<(u32, u32, u32), VkCommandBuffer>,
    fence: VkFence,
    staging_buf: VkBuffer,
    staging_mem: VkDeviceMemory,
    staging_ptr: *mut u8,
    dummy_buf: VkBuffer,
    _dummy_mem: VkDeviceMemory,
    meta_buf: VkBuffer,
    _meta_mem: VkDeviceMemory,
    argmax_vals_buf: VkBuffer,
    _argmax_vals_mem: VkDeviceMemory,
    argmax_idxs_buf: VkBuffer,
    _argmax_idxs_mem: VkDeviceMemory,
    buffers: Vec<BufAlloc>,
    pipelines: Option<VkPipelines>,
    wide_gemv: Option<GemvConfig>,
    narrow_gemv: Option<GemvConfig>,
    layer_ops: Vec<CompiledOp>,
    head_ops: Vec<CompiledOp>,
    argmax_out_buf: VkBuffer,
}

unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

fn vk_check(r: VkResult, op: &str) -> Result<(), String> {
    if r == 0 { Ok(()) } else { Err(format!("Vulkan `{op}` failed with VkResult={r}")) }
}

unsafe fn vk_sym<T>(get_proc: PfnVkGetInstanceProcAddr, inst: VkInstance, name: &str) -> Result<T, String> {
    let cs = CString::new(name).unwrap();
    let p = get_proc(inst, cs.as_ptr());
    if p.is_null() { return Err(format!("vkGetInstanceProcAddr({name}) returned null")); }
    Ok(std::mem::transmute_copy(&p))
}

impl VulkanBackend {
    pub fn init() -> Result<Self, String> {
        unsafe {
            let candidates = [
                "libvulkan.so.1",
                "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
                "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
                "/usr/lib/libvulkan.so.1",
            ];
            let mut lib: *mut c_void = ptr::null_mut();
            let mut last_err = String::new();
            for c in candidates {
                let cs = CString::new(c).unwrap();
                lib = libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !lib.is_null() { break; }
                let ep = libc::dlerror();
                if !ep.is_null() { last_err = CStr::from_ptr(ep).to_string_lossy().into_owned(); }
            }
            if lib.is_null() { return Err(format!("Failed to dlopen libvulkan.so.1: {last_err}")); }

            let get_proc_sym = CString::new("vkGetInstanceProcAddr").unwrap();
            let get_proc_raw = libc::dlsym(lib, get_proc_sym.as_ptr());
            if get_proc_raw.is_null() { return Err("dlsym(vkGetInstanceProcAddr) returned null".into()); }
            let get_proc: PfnVkGetInstanceProcAddr = std::mem::transmute_copy(&get_proc_raw);

            let vkCreateInstance: PfnVkCreateInstance = vk_sym(get_proc, ptr::null_mut(), "vkCreateInstance")?;
            let app_name = CString::new("airlith").unwrap();
            let app_info = VkApplicationInfo {
                sType: VK_STRUCTURE_TYPE_APPLICATION_INFO, pNext: ptr::null(),
                pApplicationName: app_name.as_ptr(), applicationVersion: 1,
                pEngineName: app_name.as_ptr(), engineVersion: 1, apiVersion: VK_API_VERSION_1_2,
            };
            let inst_ci = VkInstanceCreateInfo {
                sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pNext: ptr::null(), flags: 0,
                pApplicationInfo: &app_info, enabledLayerCount: 0, ppEnabledLayerNames: ptr::null(),
                enabledExtensionCount: 0, ppEnabledExtensionNames: ptr::null(),
            };
            let mut inst: VkInstance = ptr::null_mut();
            vk_check(vkCreateInstance(&inst_ci, ptr::null(), &mut inst), "vkCreateInstance")?;

            let vkEnumeratePhysicalDevices: PfnVkEnumeratePhysicalDevices = vk_sym(get_proc, inst, "vkEnumeratePhysicalDevices")?;
            let vkGetPhysicalDeviceProperties: PfnVkGetPhysicalDeviceProperties = vk_sym(get_proc, inst, "vkGetPhysicalDeviceProperties")?;
            let vkGetPhysicalDeviceQueueFamilyProperties: PfnVkGetPhysicalDeviceQueueFamilyProperties = vk_sym(get_proc, inst, "vkGetPhysicalDeviceQueueFamilyProperties")?;
            let vkGetPhysicalDeviceMemoryProperties: PfnVkGetPhysicalDeviceMemoryProperties = vk_sym(get_proc, inst, "vkGetPhysicalDeviceMemoryProperties")?;
            let vkCreateDevice: PfnVkCreateDevice = vk_sym(get_proc, inst, "vkCreateDevice")?;
            let vkGetDeviceQueue: PfnVkGetDeviceQueue = vk_sym(get_proc, inst, "vkGetDeviceQueue")?;

            let mut dev_count = 0u32;
            vk_check(vkEnumeratePhysicalDevices(inst, &mut dev_count, ptr::null_mut()), "vkEnumeratePhysicalDevices(count)")?;
            if dev_count == 0 { return Err("No Vulkan physical devices found".into()); }
            let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
            vk_check(vkEnumeratePhysicalDevices(inst, &mut dev_count, phys_devs.as_mut_ptr()), "vkEnumeratePhysicalDevices(list)")?;

            let mut chosen_pd: VkPhysicalDevice = ptr::null_mut();
            let mut chosen_score: i32 = -1;
            let mut chosen_props: VkPhysicalDevicePropertiesPadded = std::mem::zeroed();
            let mut chosen_qf = 0u32;

            for pd in phys_devs {
                let mut props: VkPhysicalDevicePropertiesPadded = std::mem::zeroed();
                vkGetPhysicalDeviceProperties(pd, &mut props);
                let mut qf_count = 0u32;
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut qf_count, ptr::null_mut());
                let mut qfs = vec![VkQueueFamilyProperties { queueFlags: 0, queueCount: 0, timestampValidBits: 0, minImageTransferGranularity: [0; 3] }; qf_count as usize];
                vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut qf_count, qfs.as_mut_ptr());
                let Some(qf_idx) = qfs.iter().position(|q| (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queueCount > 0) else { continue; };
                let dev_name = CStr::from_ptr(props.deviceName.as_ptr()).to_string_lossy();
                let mut score = match props.deviceType {
                    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 100,
                    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 50,
                    _ => 10,
                };
                if dev_name.to_lowercase().contains("llvmpipe") { score = 1; }
                if score > chosen_score { chosen_score = score; chosen_pd = pd; chosen_props = props; chosen_qf = qf_idx as u32; }
            }
            if chosen_pd.is_null() { return Err("No compute-capable Vulkan GPU found".into()); }

            let device_name = CStr::from_ptr(chosen_props.deviceName.as_ptr()).to_string_lossy().into_owned();
            let vendor = match chosen_props.vendorID { 0x1002 => "amd", 0x10DE => "nvidia", 0x8086 => "intel", _ => "vulkan" }.to_string();
            let arch_tag = format!("{vendor}-{:04x}", chosen_props.deviceID);
            let api_maj = (chosen_props.apiVersion >> 22) & 0x7f;
            let api_min = (chosen_props.apiVersion >> 12) & 0x3ff;
            let driver_info = format!("vk{api_maj}.{api_min}-drv{}", chosen_props.driverVersion);

            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            vkGetPhysicalDeviceMemoryProperties(chosen_pd, &mut mem_props);

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo { sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, pNext: ptr::null(), flags: 0, queueFamilyIndex: chosen_qf, queueCount: 1, pQueuePriorities: &prio };
            let dci = VkDeviceCreateInfo { sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext: ptr::null(), flags: 0, queueCreateInfoCount: 1, pQueueCreateInfos: &qci, enabledLayerCount: 0, ppEnabledLayerNames: ptr::null(), enabledExtensionCount: 0, ppEnabledExtensionNames: ptr::null(), pEnabledFeatures: ptr::null() };
            let mut device: VkDevice = ptr::null_mut();
            vk_check(vkCreateDevice(chosen_pd, &dci, ptr::null(), &mut device), "vkCreateDevice")?;
            let mut queue: VkQueue = ptr::null_mut();
            vkGetDeviceQueue(device, chosen_qf, 0, &mut queue);

            let fns = VkFns {
                vkCreateBuffer: vk_sym(get_proc, inst, "vkCreateBuffer")?,
                vkGetBufferMemoryRequirements: vk_sym(get_proc, inst, "vkGetBufferMemoryRequirements")?,
                vkAllocateMemory: vk_sym(get_proc, inst, "vkAllocateMemory")?,
                vkBindBufferMemory: vk_sym(get_proc, inst, "vkBindBufferMemory")?,
                vkMapMemory: vk_sym(get_proc, inst, "vkMapMemory")?,
                vkCreateDescriptorSetLayout: vk_sym(get_proc, inst, "vkCreateDescriptorSetLayout")?,
                vkCreatePipelineLayout: vk_sym(get_proc, inst, "vkCreatePipelineLayout")?,
                vkCreateShaderModule: vk_sym(get_proc, inst, "vkCreateShaderModule")?,
                vkDestroyShaderModule: vk_sym(get_proc, inst, "vkDestroyShaderModule")?,
                vkCreateComputePipelines: vk_sym(get_proc, inst, "vkCreateComputePipelines")?,
                vkCreateDescriptorPool: vk_sym(get_proc, inst, "vkCreateDescriptorPool")?,
                vkAllocateDescriptorSets: vk_sym(get_proc, inst, "vkAllocateDescriptorSets")?,
                vkUpdateDescriptorSets: vk_sym(get_proc, inst, "vkUpdateDescriptorSets")?,
                vkCreateCommandPool: vk_sym(get_proc, inst, "vkCreateCommandPool")?,
                vkAllocateCommandBuffers: vk_sym(get_proc, inst, "vkAllocateCommandBuffers")?,
                vkResetCommandBuffer: vk_sym(get_proc, inst, "vkResetCommandBuffer")?,
                vkBeginCommandBuffer: vk_sym(get_proc, inst, "vkBeginCommandBuffer")?,
                vkEndCommandBuffer: vk_sym(get_proc, inst, "vkEndCommandBuffer")?,
                vkCmdBindPipeline: vk_sym(get_proc, inst, "vkCmdBindPipeline")?,
                vkCmdBindDescriptorSets: vk_sym(get_proc, inst, "vkCmdBindDescriptorSets")?,
                vkCmdPushConstants: vk_sym(get_proc, inst, "vkCmdPushConstants")?,
                vkCmdDispatch: vk_sym(get_proc, inst, "vkCmdDispatch")?,
                vkCmdPipelineBarrier: vk_sym(get_proc, inst, "vkCmdPipelineBarrier")?,
                vkCmdCopyBuffer: vk_sym(get_proc, inst, "vkCmdCopyBuffer")?,
                vkCreateFence: vk_sym(get_proc, inst, "vkCreateFence")?,
                vkResetFences: vk_sym(get_proc, inst, "vkResetFences")?,
                vkWaitForFences: vk_sym(get_proc, inst, "vkWaitForFences")?,
                vkQueueSubmit: vk_sym(get_proc, inst, "vkQueueSubmit")?,
                vkDeviceWaitIdle: vk_sym(get_proc, inst, "vkDeviceWaitIdle")?,
                vkDestroyBuffer: vk_sym(get_proc, inst, "vkDestroyBuffer")?,
                vkFreeMemory: vk_sym(get_proc, inst, "vkFreeMemory")?,
                vkDestroyPipeline: vk_sym(get_proc, inst, "vkDestroyPipeline")?,
                vkDestroyPipelineLayout: vk_sym(get_proc, inst, "vkDestroyPipelineLayout")?,
                vkDestroyDescriptorSetLayout: vk_sym(get_proc, inst, "vkDestroyDescriptorSetLayout")?,
                vkDestroyDescriptorPool: vk_sym(get_proc, inst, "vkDestroyDescriptorPool")?,
                vkDestroyCommandPool: vk_sym(get_proc, inst, "vkDestroyCommandPool")?,
                vkDestroyFence: vk_sym(get_proc, inst, "vkDestroyFence")?,
                vkDestroyDevice: vk_sym(get_proc, inst, "vkDestroyDevice")?,
                vkDestroyInstance: vk_sym(get_proc, inst, "vkDestroyInstance")?,
            };

            let mut total_vram_bytes = 0u64;
            for hi in 0..mem_props.memoryHeapCount.min(16) as usize {
                if (mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
                    total_vram_bytes = total_vram_bytes.saturating_add(mem_props.memoryHeaps[hi].size);
                }
            }

            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..6u32).map(|i| VkDescriptorSetLayoutBinding {
                binding: i, descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, pImmutableSamplers: ptr::null(),
            }).collect();
            let dsl_ci = VkDescriptorSetLayoutCreateInfo { sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, pNext: ptr::null(), flags: 0, bindingCount: 6, pBindings: bindings.as_ptr() };
            let mut ds_layout: VkDescriptorSetLayout = 0;
            vk_check((fns.vkCreateDescriptorSetLayout)(device, &dsl_ci, ptr::null(), &mut ds_layout), "vkCreateDescriptorSetLayout")?;

            let pc_range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 32 };
            let pl_ci = VkPipelineLayoutCreateInfo { sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, pNext: ptr::null(), flags: 0, setLayoutCount: 1, pSetLayouts: &ds_layout, pushConstantRangeCount: 1, pPushConstantRanges: &pc_range };
            let mut pipe_layout: VkPipelineLayout = 0;
            vk_check((fns.vkCreatePipelineLayout)(device, &pl_ci, ptr::null(), &mut pipe_layout), "vkCreatePipelineLayout")?;

            let pool_size = VkDescriptorPoolSize { typ: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 8192 * 6 };
            let dp_ci = VkDescriptorPoolCreateInfo { sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, pNext: ptr::null(), flags: 0, maxSets: 8192, poolSizeCount: 1, pPoolSizes: &pool_size };
            let mut ds_pool: VkDescriptorPool = 0;
            vk_check((fns.vkCreateDescriptorPool)(device, &dp_ci, ptr::null(), &mut ds_pool), "vkCreateDescriptorPool")?;

            let cp_ci = VkCommandPoolCreateInfo { sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, pNext: ptr::null(), flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex: chosen_qf };
            let mut cmd_pool: VkCommandPool = ptr::null_mut();
            vk_check((fns.vkCreateCommandPool)(device, &cp_ci, ptr::null(), &mut cmd_pool), "vkCreateCommandPool")?;

            let cb_ai = VkCommandBufferAllocateInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, pNext: ptr::null(), commandPool: cmd_pool, level: 0, commandBufferCount: 2 };
            let mut cbs = [ptr::null_mut(); 2];
            vk_check((fns.vkAllocateCommandBuffers)(device, &cb_ai, cbs.as_mut_ptr()), "vkAllocateCommandBuffers")?;

            let f_ci = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: ptr::null(), flags: 0 };
            let mut fence: VkFence = 0;
            vk_check((fns.vkCreateFence)(device, &f_ci, ptr::null(), &mut fence), "vkCreateFence")?;

            let (staging_buf, staging_mem) = Self::create_raw_buffer(device, &mem_props, &fns, STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)?;
            let mut mapped: *mut c_void = ptr::null_mut();
            vk_check((fns.vkMapMemory)(device, staging_mem, 0, STAGING_BYTES as u64, 0, &mut mapped), "vkMapMemory")?;

            let (dummy_buf, dummy_mem) = Self::create_raw_buffer(device, &mem_props, &fns, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?;
            let (meta_buf, meta_mem) = Self::create_raw_buffer(device, &mem_props, &fns, MAX_BATCH_SIZE * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?;
            let (argmax_vals_buf, argmax_vals_mem) = Self::create_raw_buffer(device, &mem_props, &fns, MAX_BATCH_SIZE * (ARGMAX_PARTS as usize) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?;
            let (argmax_idxs_buf, argmax_idxs_mem) = Self::create_raw_buffer(device, &mem_props, &fns, MAX_BATCH_SIZE * (ARGMAX_PARTS as usize) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?;

            Ok(Self {
                _lib: lib,
                instance: inst,
                info: BackendInfo { vendor, backend_kind: "vulkan-spirv".to_string(), device_name, arch_tag, driver_info },
                device, queue, mem_props, total_vram_bytes, allocated_bytes: 0, fns, ds_layout, pipe_layout, ds_pool,
                ds_cache: Mutex::new(HashMap::new()),
                cmd_pool, util_cmd: cbs[0], dynamic_cmd: cbs[1], cmd_cache: HashMap::new(),
                fence, staging_buf, staging_mem, staging_ptr: mapped as *mut u8,
                dummy_buf, _dummy_mem: dummy_mem, meta_buf, _meta_mem: meta_mem,
                argmax_vals_buf, _argmax_vals_mem: argmax_vals_mem, argmax_idxs_buf, _argmax_idxs_mem: argmax_idxs_mem,
                buffers: Vec::new(), pipelines: None, wide_gemv: None, narrow_gemv: None,
                layer_ops: Vec::new(), head_ops: Vec::new(), argmax_out_buf: 0,
            })
        }
    }

    fn find_mem_type(props: &VkPhysicalDeviceMemoryProperties, type_bits: u32, req_flags: VkFlags) -> Option<u32> {
        for i in 0..props.memoryTypeCount {
            if (type_bits & (1 << i)) != 0 && (props.memoryTypes[i as usize].propertyFlags & req_flags) == req_flags {
                return Some(i);
            }
        }
        None
    }

    unsafe fn create_raw_buffer(device: VkDevice, mem_props: &VkPhysicalDeviceMemoryProperties, fns: &VkFns, bytes: usize, usage: VkFlags, req_mem: VkFlags) -> Result<(VkBuffer, VkDeviceMemory), String> {
        let size = (bytes.max(16) + 15) & !15;
        let bci = VkBufferCreateInfo { sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, pNext: ptr::null(), flags: 0, size: size as u64, usage, sharingMode: VK_SHARING_MODE_EXCLUSIVE, queueFamilyIndexCount: 0, pQueueFamilyIndices: ptr::null() };
        let mut buf: VkBuffer = 0;
        vk_check((fns.vkCreateBuffer)(device, &bci, ptr::null(), &mut buf), "vkCreateBuffer")?;
        let mut req: VkMemoryRequirements = std::mem::zeroed();
        (fns.vkGetBufferMemoryRequirements)(device, buf, &mut req);
        let mem_idx = Self::find_mem_type(mem_props, req.memoryTypeBits, req_mem)
            .or_else(|| Self::find_mem_type(mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            .ok_or("No suitable Vulkan memory type found")?;
        let mai = VkMemoryAllocateInfo { sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pNext: ptr::null(), allocationSize: req.size, memoryTypeIndex: mem_idx };
        let mut mem: VkDeviceMemory = 0;
        vk_check((fns.vkAllocateMemory)(device, &mai, ptr::null(), &mut mem), "vkAllocateMemory")?;
        vk_check((fns.vkBindBufferMemory)(device, buf, mem, 0), "vkBindBufferMemory")?;
        Ok((buf, mem))
    }

    fn build_pipeline(&self, label: &str, spv: &[u32]) -> Result<VkPipeline, String> {
        unsafe {
            let sm_ci = VkShaderModuleCreateInfo { sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, pNext: ptr::null(), flags: 0, codeSize: spv.len() * 4, pCode: spv.as_ptr() };
            let mut sm: VkShaderModule = 0;
            vk_check((self.fns.vkCreateShaderModule)(self.device, &sm_ci, ptr::null(), &mut sm), &format!("vkCreateShaderModule({label})"))?;
            let entry = CString::new("main").unwrap();
            let cp_ci = VkComputePipelineCreateInfo {
                sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, pNext: ptr::null(), flags: 0,
                stage: VkPipelineShaderStageCreateInfo { sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, pNext: ptr::null(), flags: 0, stage: VK_SHADER_STAGE_COMPUTE_BIT, module: sm, pName: entry.as_ptr(), pSpecializationInfo: ptr::null() },
                layout: self.pipe_layout, basePipelineHandle: 0, basePipelineIndex: -1,
            };
            let mut pipe: VkPipeline = 0;
            let res = (self.fns.vkCreateComputePipelines)(self.device, 0, 1, &cp_ci, ptr::null(), &mut pipe);
            (self.fns.vkDestroyShaderModule)(self.device, sm, ptr::null());
            vk_check(res, &format!("vkCreateComputePipelines({label})"))?;
            Ok(pipe)
        }
    }

    fn submit_and_wait(&self, cmd: VkCommandBuffer) -> Result<(), String> {
        unsafe {
            vk_check((self.fns.vkResetFences)(self.device, 1, &self.fence), "vkResetFences")?;
            let si = VkSubmitInfo { sType: VK_STRUCTURE_TYPE_SUBMIT_INFO, pNext: ptr::null(), waitSemaphoreCount: 0, pWaitSemaphores: ptr::null(), pWaitDstStageMask: ptr::null(), commandBufferCount: 1, pCommandBuffers: &cmd, signalSemaphoreCount: 0, pSignalSemaphores: ptr::null() };
            vk_check((self.fns.vkQueueSubmit)(self.queue, 1, &si, self.fence), "vkQueueSubmit")?;
            vk_check((self.fns.vkWaitForFences)(self.device, 1, &self.fence, 1, u64::MAX), "vkWaitForFences")
        }
    }

    fn get_or_create_ds(&self, key: [VkBuffer; 6]) -> Result<VkDescriptorSet, String> {
        let mut cache = self.ds_cache.lock().unwrap();
        if let Some(&ds) = cache.get(&key) { return Ok(ds); }
        unsafe {
            let ds_ai = VkDescriptorSetAllocateInfo { sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pNext: ptr::null(), descriptorPool: self.ds_pool, descriptorSetCount: 1, pSetLayouts: &self.ds_layout };
            let mut ds: VkDescriptorSet = 0;
            vk_check((self.fns.vkAllocateDescriptorSets)(self.device, &ds_ai, &mut ds), "vkAllocateDescriptorSets")?;
            let mut infos = [VkDescriptorBufferInfo { buffer: self.dummy_buf, offset: 0, range: VK_WHOLE_SIZE }; 6];
            let mut writes: [VkWriteDescriptorSet; 6] = std::mem::zeroed();
            for i in 0..6 {
                infos[i].buffer = key[i];
                writes[i] = VkWriteDescriptorSet { sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, pNext: ptr::null(), dstSet: ds, dstBinding: i as u32, dstArrayElement: 0, descriptorCount: 1, descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pImageInfo: ptr::null(), pBufferInfo: &infos[i], pTexelBufferView: ptr::null() };
            }
            (self.fns.vkUpdateDescriptorSets)(self.device, 6, writes.as_ptr(), 0, ptr::null());
            cache.insert(key, ds);
            Ok(ds)
        }
    }

    unsafe fn emit_barrier(&self, cmd: VkCommandBuffer, src_stage: VkFlags, dst_stage: VkFlags, src_acc: VkFlags, dst_acc: VkFlags) {
        let barrier = VkMemoryBarrier { sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER, pNext: ptr::null(), srcAccessMask: src_acc, dstAccessMask: dst_acc };
        (self.fns.vkCmdPipelineBarrier)(cmd, src_stage, dst_stage, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
    }

    fn record_dispatch_smart(
        &self, cmd: VkCommandBuffer, pipe: VkPipeline, key: [VkBuffer; 6], pc: &[u32; 8],
        grid: (u32, u32, u32), reads: &[VkBuffer], writes: &[VkBuffer],
        dirty_writes: &mut Vec<VkBuffer>, last_pipe: &mut VkPipeline, barriers_emitted: &mut usize,
    ) -> Result<(), String> {
        let hazard = reads.iter().any(|b| dirty_writes.contains(b)) || writes.iter().any(|b| dirty_writes.contains(b));
        let ds = self.get_or_create_ds(key)?;
        unsafe {
            if hazard {
                self.emit_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                dirty_writes.clear();
                *barriers_emitted += 1;
            }
            if pipe != *last_pipe {
                (self.fns.vkCmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                *last_pipe = pipe;
            }
            (self.fns.vkCmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_layout, 0, 1, &ds, 0, ptr::null());
            (self.fns.vkCmdPushConstants)(cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.as_ptr() as *const c_void);
            (self.fns.vkCmdDispatch)(cmd, grid.0.max(1), grid.1.max(1), grid.2.max(1));
        }
        for &w in writes { if !dirty_writes.contains(&w) { dirty_writes.push(w); } }
        Ok(())
    }

    fn record_op_smart(
        &self, cmd: VkCommandBuffer, op: &CompiledOp, batch: u32, rms_src_row_off: u32,
        dirty_writes: &mut Vec<VkBuffer>, last_pipe: &mut VkPipeline, barriers_emitted: &mut usize,
    ) -> Result<(), String> {
        let pipes = self.pipelines.as_ref().ok_or("Vulkan pipelines not compiled")?;
        let d = self.dummy_buf;
        let mb = self.meta_buf;
        match *op {
            CompiledOp::EmbedLookup { out, weight, dim, scale } => {
                let bo = self.buffers[out].buffer; let bw = self.buffers[weight].buffer;
                self.record_dispatch_smart(cmd, pipes.embed, [bo, bw, d, d, d, mb], &[dim, scale.to_bits(), 0, 0, 0, 0, 0, 0], ((dim + 255) / 256, batch, 1), &[bw, mb], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::PosEmbedAdd { inout, pos_weight, type_weight, dim } => {
                let bio = self.buffers[inout].buffer;
                let bpw = self.buffers[pos_weight].buffer;
                let btw = type_weight.map(|w| self.buffers[w].buffer).unwrap_or(d);
                let has_t = if type_weight.is_some() { 1 } else { 0 };
                self.record_dispatch_smart(cmd, pipes.pos_embed_add, [bio, bpw, btw, d, d, mb], &[dim, has_t, 0, 0, 0, 0, 0, 0], ((dim + 255) / 256, batch, 1), &[bio, bpw, btw, mb], &[bio], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::FusedRMSNorm { out, input, weight, n, eps, weight_offset, num_heads } => {
                let bo = self.buffers[out].buffer; let bi = self.buffers[input].buffer;
                let bw = weight.map(|w| self.buffers[w].buffer).unwrap_or(d);
                let has_w = if weight.is_some() { 1 } else { 0 };
                self.record_dispatch_smart(cmd, pipes.rmsnorm, [bo, bi, bw, d, d, d], &[n, eps.to_bits(), rms_src_row_off * num_heads, has_w, weight_offset.to_bits(), 0, 0, 0], (batch * num_heads, 1, 1), &[bi, bw], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::LayerNorm { out, input, weight, bias, n, eps } => {
                let bo = self.buffers[out].buffer; let bi = self.buffers[input].buffer;
                let bw = self.buffers[weight].buffer;
                let bb = bias.map(|b| self.buffers[b].buffer).unwrap_or(d);
                let has_b = if bias.is_some() { 1 } else { 0 };
                self.record_dispatch_smart(cmd, pipes.layernorm, [bo, bi, bw, bb, d, d], &[n, eps.to_bits(), rms_src_row_off, has_b, 0, 0, 0, 0], (batch, 1, 1), &[bi, bw, bb], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::TileGEMM { out, input, weight, bias, out_dim, in_dim } => {
                let bo = self.buffers[out].buffer; let bi = self.buffers[input].buffer;
                let bb = bias.map(|b| self.buffers[b].buffer).unwrap_or(d);
                let has_bias = if bias.is_some() { 1 } else { 0 };
                if batch == 1 {
                    let chosen = if out_dim >= 2048 { self.wide_gemv } else { self.narrow_gemv };
                    match weight {
                        WeightRef::Q4 { qs, scales } => {
                            let cfg = chosen.filter(|c| c.is_q4 && (in_dim % c.vec_width) == 0).unwrap_or(pipes.q4_gemv[0].0);
                            let (_, pipe) = pipes.q4_gemv[cfg.id];
                            let bq = self.buffers[qs].buffer; let bs = self.buffers[scales].buffer;
                            let rpw = cfg.rows_per_wg();
                            self.record_dispatch_smart(cmd, pipe, [bo, bi, bq, bs, bb, d], &[out_dim, in_dim, has_bias, 0, 0, 0, 0, 0], ((out_dim + rpw - 1) / rpw, 1, 1), &[bi, bq, bs, bb], &[bo], dirty_writes, last_pipe, barriers_emitted)
                        }
                        WeightRef::Bf16(wb) => {
                            let cfg = chosen.filter(|c| !c.is_q4 && (in_dim % c.vec_width) == 0).unwrap_or(pipes.bf16_gemv[0].0);
                            let (_, pipe) = pipes.bf16_gemv[cfg.id];
                            let bw = self.buffers[wb].buffer;
                            let rpw = cfg.rows_per_wg();
                            self.record_dispatch_smart(cmd, pipe, [bo, bi, bw, bb, d, d], &[out_dim, in_dim, has_bias, 0, 0, 0, 0, 0], ((out_dim + rpw - 1) / rpw, 1, 1), &[bi, bw, bb], &[bo], dirty_writes, last_pipe, barriers_emitted)
                        }
                    }
                } else {
                    let bt: u32 = if batch <= 4 { 4 } else { 8 };
                    let gx = (out_dim + 3) / 4;
                    let gy = (batch + bt - 1) / bt;
                    match weight {
                        WeightRef::Q4 { qs, scales } => {
                            let pipe = if bt == 4 { pipes.gemm_q4_bt4 } else { pipes.gemm_q4_bt8 };
                            let bq = self.buffers[qs].buffer; let bs = self.buffers[scales].buffer;
                            self.record_dispatch_smart(cmd, pipe, [bo, bi, bq, bs, bb, d], &[out_dim, in_dim, has_bias, batch, 0, 0, 0, 0], (gx, gy, 1), &[bi, bq, bs, bb], &[bo], dirty_writes, last_pipe, barriers_emitted)
                        }
                        WeightRef::Bf16(wb) => {
                            let pipe = if bt == 4 { pipes.gemm_bf16_bt4 } else { pipes.gemm_bf16_bt8 };
                            let bw = self.buffers[wb].buffer;
                            self.record_dispatch_smart(cmd, pipe, [bo, bi, bw, bb, d, d], &[out_dim, in_dim, has_bias, batch, 0, 0, 0, 0], (gx, gy, 1), &[bi, bw, bb], &[bo], dirty_writes, last_pipe, barriers_emitted)
                        }
                    }
                }
            }
            CompiledOp::RoPE { inout, num_heads, head_dim, neg_log2_theta, rotary_pairs, freq_dim, inv_rope_factor } => {
                let bv = self.buffers[inout].buffer;
                self.record_dispatch_smart(cmd, pipes.rope, [bv, d, d, d, d, mb], &[num_heads, head_dim, neg_log2_theta.to_bits(), rotary_pairs, freq_dim, inv_rope_factor.to_bits(), 0, 0], (num_heads, batch, 1), &[bv, mb], &[bv], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::KVCacheWritePaged { k_pool, v_pool, k, v, block_table, block_size, max_blocks_per_seq, kv_dim } => {
                let bkp = self.buffers[k_pool].buffer; let bvp = self.buffers[v_pool].buffer;
                let bki = self.buffers[k].buffer; let bvi = self.buffers[v].buffer; let bbt = self.buffers[block_table].buffer;
                let half_kv = kv_dim / 2;
                self.record_dispatch_smart(cmd, pipes.kv_write, [bkp, bvp, bki, bvi, bbt, mb], &[block_size, max_blocks_per_seq, kv_dim, 0, 0, 0, 0, 0], ((half_kv + 127) / 128, batch, 1), &[bki, bvi, bbt, mb], &[bkp, bvp], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::PagedAttn { out, q, k_pool, v_pool, block_table, block_size, max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, sliding_window, logit_softcap } => {
                let pipe = *pipes.paged_attn.get(&head_dim).ok_or_else(|| format!("No Vulkan PagedAttn pipeline for head_dim={head_dim}"))?;
                let bo = self.buffers[out].buffer; let bq = self.buffers[q].buffer;
                let bkp = self.buffers[k_pool].buffer; let bvp = self.buffers[v_pool].buffer; let bbt = self.buffers[block_table].buffer;
                let gqa_group = num_heads / num_kv_heads;
                self.record_dispatch_smart(cmd, pipe, [bo, bq, bkp, bvp, bbt, mb], &[block_size, max_blocks_per_seq, num_heads, num_kv_heads, gqa_group, scale.to_bits(), sliding_window, logit_softcap.to_bits()], (num_heads, batch, 1), &[bq, bkp, bvp, bbt, mb], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::GatedAct { out, gate, up, size, act } => {
                let bo = self.buffers[out].buffer; let bg = self.buffers[gate].buffer; let bu = self.buffers[up].buffer;
                self.record_dispatch_smart(cmd, pipes.gated_act, [bo, bg, bu, d, d, d], &[size, act as u32, 0, 0, 0, 0, 0, 0], ((size + 255) / 256, batch, 1), &[bg, bu], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::ElemAct { inout, size, act } => {
                let bio = self.buffers[inout].buffer;
                self.record_dispatch_smart(cmd, pipes.elem_act, [bio, d, d, d, d, d], &[size, act as u32, 0, 0, 0, 0, 0, 0], ((size + 255) / 256, batch, 1), &[bio], &[bio], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::ResidualAdd { inout, addend, n, alpha, beta } => {
                let bio = self.buffers[inout].buffer; let bad = self.buffers[addend].buffer;
                self.record_dispatch_smart(cmd, pipes.residual_add, [bio, bad, d, d, d, d], &[n, alpha.to_bits(), beta.to_bits(), 0, 0, 0, 0, 0], ((n + 255) / 256, batch, 1), &[bio, bad], &[bio], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::ElemScale { inout, weight, scale, n } => {
                let bio = self.buffers[inout].buffer;
                let bw = weight.map(|w| self.buffers[w].buffer).unwrap_or(d);
                let has_w = if weight.is_some() { 1 } else { 0 };
                self.record_dispatch_smart(cmd, pipes.elem_scale, [bio, bw, d, d, d, d], &[n, scale.to_bits(), has_w, 0, 0, 0, 0, 0], ((n + 255) / 256, batch, 1), &[bio, bw], &[bio], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::CopySlice { out, src, src_stride, src_offset, size } => {
                let bo = self.buffers[out].buffer; let bs = self.buffers[src].buffer;
                self.record_dispatch_smart(cmd, pipes.copy_slice, [bo, bs, d, d, d, d], &[size, src_stride, src_offset, 0, 0, 0, 0, 0], ((size + 255) / 256, batch, 1), &[bs], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::LogitSoftcap { inout, cap, n } => {
                let bio = self.buffers[inout].buffer;
                self.record_dispatch_smart(cmd, pipes.logit_softcap, [bio, d, d, d, d, d], &[n, cap.to_bits(), 0, 0, 0, 0, 0, 0], ((n + 255) / 256, batch, 1), &[bio], &[bio], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::FusedResidualRMSNorm { inout_x, addend, out_norm, weight, n, eps, weight_offset } => {
                let bx = self.buffers[inout_x].buffer; let ba = self.buffers[addend].buffer;
                let bo = self.buffers[out_norm].buffer; let bw = self.buffers[weight].buffer;
                self.record_dispatch_smart(cmd, pipes.fused_res_rmsnorm, [bx, ba, bo, bw, d, d], &[n, eps.to_bits(), weight_offset.to_bits(), 0, 0, 0, 0, 0], (batch, 1, 1), &[bx, ba, bw], &[bx, bo], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::FusedGateUpAct { out, input, w_gate, w_up, out_dim, in_dim, act } => {
                let bo = self.buffers[out].buffer; let bi = self.buffers[input].buffer;
                let bt: u32 = if batch == 1 { 1 } else { 4 };
                let gx = (out_dim + 3) / 4; let gy = (batch + bt - 1) / bt;
                match (w_gate, w_up) {
                    (WeightRef::Q4 { qs: gq, scales: gs }, WeightRef::Q4 { qs: uq, scales: us }) => {
                        let pipe = if bt == 1 { pipes.fused_gus_q4_bt1 } else { pipes.fused_gus_q4_bt4 };
                        let (bgq, bgs, buq, bus) = (self.buffers[gq].buffer, self.buffers[gs].buffer, self.buffers[uq].buffer, self.buffers[us].buffer);
                        self.record_dispatch_smart(cmd, pipe, [bo, bi, bgq, bgs, buq, bus], &[out_dim, in_dim, batch, act as u32, 0, 0, 0, 0], (gx, gy, 1), &[bi, bgq, bgs, buq, bus], &[bo], dirty_writes, last_pipe, barriers_emitted)
                    }
                    (WeightRef::Bf16(wg), WeightRef::Bf16(wu)) => {
                        let pipe = if bt == 1 { pipes.fused_gus_bf16_bt1 } else { pipes.fused_gus_bf16_bt4 };
                        let (bwg, bwu) = (self.buffers[wg].buffer, self.buffers[wu].buffer);
                        self.record_dispatch_smart(cmd, pipe, [bo, bi, bwg, bwu, d, d], &[out_dim, in_dim, batch, act as u32, 0, 0, 0, 0], (gx, gy, 1), &[bi, bwg, bwu], &[bo], dirty_writes, last_pipe, barriers_emitted)
                    }
                    _ => Err("Mismatched quant in Vulkan FusedGateUpAct".into()),
                }
            }
            CompiledOp::MoERouter { scores, topk_ids, topk_weights, per_expert_scale, num_experts, top_k, norm_topk } => {
                let b_sc = self.buffers[scores].buffer;
                let b_ids = self.buffers[topk_ids].buffer;
                let b_w = self.buffers[topk_weights].buffer;
                let b_es = per_expert_scale.map(|w| self.buffers[w].buffer).unwrap_or(d);
                let has_es = if per_expert_scale.is_some() { 1 } else { 0 };
                self.record_dispatch_smart(cmd, pipes.moe_router, [b_ids, b_w, b_sc, b_es, d, d], &[num_experts, top_k, if norm_topk { 1 } else { 0 }, has_es, 0, 0, 0, 0], (batch, 1, 1), &[b_sc, b_es], &[b_ids, b_w], dirty_writes, last_pipe, barriers_emitted)
            }
            CompiledOp::MoEExperts { out, input, topk_ids, topk_weights, gate_up_weight, down_weight, act_scratch, num_experts: _, top_k, hidden_size, moe_intermediate, act } => {
                let b_out = self.buffers[out].buffer;
                let b_in = self.buffers[input].buffer;
                let b_ids = self.buffers[topk_ids].buffer;
                let b_tw = self.buffers[topk_weights].buffer;
                let b_act = self.buffers[act_scratch].buffer;
                match gate_up_weight {
                    WeightRef::Q4 { qs, scales } => {
                        let bgq = self.buffers[qs].buffer; let bgs = self.buffers[scales].buffer;
                        self.record_dispatch_smart(cmd, pipes.moe_gu_q4, [b_act, b_in, bgq, bgs, b_ids, d], &[moe_intermediate, hidden_size, top_k, act as u32, 0, 0, 0, 0], ((moe_intermediate + 1) / 2, top_k, batch), &[b_in, bgq, bgs, b_ids], &[b_act], dirty_writes, last_pipe, barriers_emitted)?;
                    }
                    WeightRef::Bf16(w) => {
                        let bgw = self.buffers[w].buffer;
                        self.record_dispatch_smart(cmd, pipes.moe_gu_bf16, [b_act, b_in, bgw, d, b_ids, d], &[moe_intermediate, hidden_size, top_k, act as u32, 0, 0, 0, 0], ((moe_intermediate + 1) / 2, top_k, batch), &[b_in, bgw, b_ids], &[b_act], dirty_writes, last_pipe, barriers_emitted)?;
                    }
                }
                match down_weight {
                    WeightRef::Q4 { qs, scales } => {
                        let bdq = self.buffers[qs].buffer; let bds = self.buffers[scales].buffer;
                        self.record_dispatch_smart(cmd, pipes.moe_down_q4, [b_out, b_act, bdq, bds, b_ids, b_tw], &[hidden_size, moe_intermediate, top_k, 0, 0, 0, 0, 0], ((hidden_size + 1) / 2, batch, 1), &[b_act, bdq, bds, b_ids, b_tw], &[b_out], dirty_writes, last_pipe, barriers_emitted)
                    }
                    WeightRef::Bf16(w) => {
                        let bdw = self.buffers[w].buffer;
                        self.record_dispatch_smart(cmd, pipes.moe_down_bf16, [b_out, b_act, bdw, d, b_ids, b_tw], &[hidden_size, moe_intermediate, top_k, 0, 0, 0, 0, 0], ((hidden_size + 1) / 2, batch, 1), &[b_act, bdw, b_ids, b_tw], &[b_out], dirty_writes, last_pipe, barriers_emitted)
                    }
                }
            }
            CompiledOp::Argmax { out_idx, logits, n } => {
                let bo = self.buffers[out_idx].buffer; let bl = self.buffers[logits].buffer;
                let pv = self.argmax_vals_buf; let pi = self.argmax_idxs_buf;
                self.record_dispatch_smart(cmd, pipes.argmax_stage1, [pv, pi, bl, d, d, d], &[n, ARGMAX_PARTS * 256, ARGMAX_PARTS, 0, 0, 0, 0, 0], (ARGMAX_PARTS, batch, 1), &[bl], &[pv, pi], dirty_writes, last_pipe, barriers_emitted)?;
                self.record_dispatch_smart(cmd, pipes.argmax_stage2, [bo, pv, pi, d, d, d], &[ARGMAX_PARTS, 0, 0, 0, 0, 0, 0, 0], (1, batch, 1), &[pv, pi], &[bo], dirty_writes, last_pipe, barriers_emitted)
            }
        }
    }

    fn record_batch_cmd(&self, cmd: VkCommandBuffer, batch: u32, head_src_row: u32, head_count: u32, reusable: bool) -> Result<usize, String> {
        let mut dirty_writes: Vec<VkBuffer> = Vec::with_capacity(16);
        let mut last_pipe: VkPipeline = 0;
        let mut barriers_emitted: usize = 0;
        unsafe {
            vk_check((self.fns.vkResetCommandBuffer)(cmd, 0), "vkResetCommandBuffer")?;
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(),
                flags: if reusable { 0 } else { VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT },
                pInheritanceInfo: ptr::null(),
            };
            vk_check((self.fns.vkBeginCommandBuffer)(cmd, &bi), "vkBeginCommandBuffer")?;
            let cp_meta = VkBufferCopy { srcOffset: 0, dstOffset: 0, size: (batch as u64) * 16 };
            (self.fns.vkCmdCopyBuffer)(cmd, self.staging_buf, self.meta_buf, 1, &cp_meta);
            self.emit_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        for op in &self.layer_ops {
            self.record_op_smart(cmd, op, batch, 0, &mut dirty_writes, &mut last_pipe, &mut barriers_emitted)?;
        }
        if head_count > 0 {
            for op in &self.head_ops {
                self.record_op_smart(cmd, op, head_count, head_src_row, &mut dirty_writes, &mut last_pipe, &mut barriers_emitted)?;
            }
            unsafe {
                self.emit_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                let cp_res = VkBufferCopy { srcOffset: 0, dstOffset: RESULT_STAGING_OFF as u64, size: (head_count as u64) * 4 };
                (self.fns.vkCmdCopyBuffer)(cmd, self.argmax_out_buf, self.staging_buf, 1, &cp_res);
            }
        }
        unsafe { vk_check((self.fns.vkEndCommandBuffer)(cmd), "vkEndCommandBuffer")?; }
        Ok(barriers_emitted)
    }

    fn alloc_reusable_cmd(&self) -> Result<VkCommandBuffer, String> {
        let cb_ai = VkCommandBufferAllocateInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, pNext: ptr::null(), commandPool: self.cmd_pool, level: 0, commandBufferCount: 1 };
        let mut cb: VkCommandBuffer = ptr::null_mut();
        unsafe { vk_check((self.fns.vkAllocateCommandBuffers)(self.device, &cb_ai, &mut cb), "vkAllocateCommandBuffers(cache)")?; }
        Ok(cb)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.vkDeviceWaitIdle)(self.device);
            if let Some(pipes) = self.pipelines.take() {
                let single = [
                    pipes.embed, pipes.pos_embed_add, pipes.rmsnorm, pipes.layernorm, pipes.rope,
                    pipes.kv_write, pipes.gated_act, pipes.elem_act, pipes.residual_add,
                    pipes.elem_scale, pipes.copy_slice, pipes.logit_softcap, pipes.fused_res_rmsnorm,
                    pipes.fused_gus_q4_bt1, pipes.fused_gus_q4_bt4, pipes.fused_gus_bf16_bt1,
                    pipes.fused_gus_bf16_bt4, pipes.gemm_q4_bt4, pipes.gemm_q4_bt8,
                    pipes.gemm_bf16_bt4, pipes.gemm_bf16_bt8, pipes.moe_router, pipes.moe_gu_q4,
                    pipes.moe_down_q4, pipes.moe_gu_bf16, pipes.moe_down_bf16,
                    pipes.argmax_stage1, pipes.argmax_stage2,
                ];
                for p in single {
                    if p != 0 { (self.fns.vkDestroyPipeline)(self.device, p, ptr::null()); }
                }
                for (_, p) in pipes.paged_attn {
                    if p != 0 { (self.fns.vkDestroyPipeline)(self.device, p, ptr::null()); }
                }
                for (_, p) in pipes.bf16_gemv {
                    if p != 0 { (self.fns.vkDestroyPipeline)(self.device, p, ptr::null()); }
                }
                for (_, p) in pipes.q4_gemv {
                    if p != 0 { (self.fns.vkDestroyPipeline)(self.device, p, ptr::null()); }
                }
            }
            for b in self.buffers.drain(..) {
                (self.fns.vkDestroyBuffer)(self.device, b.buffer, ptr::null());
                (self.fns.vkFreeMemory)(self.device, b.memory, ptr::null());
            }
            for (buf, mem) in [
                (self.staging_buf, self.staging_mem),
                (self.dummy_buf, self._dummy_mem),
                (self.meta_buf, self._meta_mem),
                (self.argmax_vals_buf, self._argmax_vals_mem),
                (self.argmax_idxs_buf, self._argmax_idxs_mem),
            ] {
                if buf != 0 { (self.fns.vkDestroyBuffer)(self.device, buf, ptr::null()); }
                if mem != 0 { (self.fns.vkFreeMemory)(self.device, mem, ptr::null()); }
            }
            if self.fence != 0 { (self.fns.vkDestroyFence)(self.device, self.fence, ptr::null()); }
            if !self.cmd_pool.is_null() { (self.fns.vkDestroyCommandPool)(self.device, self.cmd_pool, ptr::null()); }
            if self.ds_pool != 0 { (self.fns.vkDestroyDescriptorPool)(self.device, self.ds_pool, ptr::null()); }
            if self.pipe_layout != 0 { (self.fns.vkDestroyPipelineLayout)(self.device, self.pipe_layout, ptr::null()); }
            if self.ds_layout != 0 { (self.fns.vkDestroyDescriptorSetLayout)(self.device, self.ds_layout, ptr::null()); }
            if !self.device.is_null() { (self.fns.vkDestroyDevice)(self.device, ptr::null()); }
            if !self.instance.is_null() { (self.fns.vkDestroyInstance)(self.instance, ptr::null()); }
        }
    }
}

impl GpuBackend for VulkanBackend {
    fn info(&self) -> &BackendInfo { &self.info }
    fn bind_thread(&self) -> Result<(), String> { Ok(()) }
    fn memory_info(&self) -> (u64, u64) { (self.allocated_bytes as u64, self.total_vram_bytes) }

    fn alloc(&mut self, bytes: usize) -> Result<GpuBuf, String> {
        let (buffer, memory) = unsafe {
            Self::create_raw_buffer(self.device, &self.mem_props, &self.fns, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)?
        };
        let id = self.buffers.len();
        self.buffers.push(BufAlloc { buffer, memory, size: bytes });
        self.allocated_bytes = self.allocated_bytes.saturating_add(bytes);
        Ok(id)
    }

    fn copy_htod(&self, dst: GpuBuf, src: &[u8]) -> Result<(), String> {
        let dst_buf = self.buffers[dst].buffer;
        let mut offset = 0usize;
        while offset < src.len() {
            let chunk = (src.len() - offset).min(STAGING_BYTES);
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr().add(offset), self.staging_ptr, chunk);
                vk_check((self.fns.vkResetCommandBuffer)(self.util_cmd, 0), "vkResetCommandBuffer")?;
                let bi = VkCommandBufferBeginInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(), flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ptr::null() };
                vk_check((self.fns.vkBeginCommandBuffer)(self.util_cmd, &bi), "vkBeginCommandBuffer")?;
                let region = VkBufferCopy { srcOffset: 0, dstOffset: offset as u64, size: chunk as u64 };
                (self.fns.vkCmdCopyBuffer)(self.util_cmd, self.staging_buf, dst_buf, 1, &region);
                vk_check((self.fns.vkEndCommandBuffer)(self.util_cmd), "vkEndCommandBuffer")?;
            }
            self.submit_and_wait(self.util_cmd)?;
            offset += chunk;
        }
        Ok(())
    }

    fn copy_dtoh(&self, dst: &mut [u8], src: GpuBuf) -> Result<(), String> {
        let src_buf = self.buffers[src].buffer;
        let mut offset = 0usize;
        while offset < dst.len() {
            let chunk = (dst.len() - offset).min(STAGING_BYTES);
            unsafe {
                vk_check((self.fns.vkResetCommandBuffer)(self.util_cmd, 0), "vkResetCommandBuffer")?;
                let bi = VkCommandBufferBeginInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(), flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ptr::null() };
                vk_check((self.fns.vkBeginCommandBuffer)(self.util_cmd, &bi), "vkBeginCommandBuffer")?;
                let region = VkBufferCopy { srcOffset: offset as u64, dstOffset: 0, size: chunk as u64 };
                (self.fns.vkCmdCopyBuffer)(self.util_cmd, src_buf, self.staging_buf, 1, &region);
                vk_check((self.fns.vkEndCommandBuffer)(self.util_cmd), "vkEndCommandBuffer")?;
            }
            self.submit_and_wait(self.util_cmd)?;
            unsafe { ptr::copy_nonoverlapping(self.staging_ptr, dst.as_mut_ptr().add(offset), chunk); }
            offset += chunk;
        }
        Ok(())
    }

    fn synthesize_and_compile(&mut self, head_dims: &[u32]) -> Result<(Vec<u8>, &'static str, f64), String> {
        let t0 = Instant::now();
        let mut total_bytes = Vec::new();
        let mut add_spv = |s: &[u32]| { for &w in s { total_bytes.extend_from_slice(&w.to_le_bytes()); } };

        let hds: Vec<u32> = if head_dims.is_empty() { vec![64] } else { head_dims.to_vec() };
        let mut paged_attn = HashMap::new();
        for hd in hds {
            let spv = emit_spv_paged_attn(hd);
            add_spv(&spv);
            let pipe = self.build_pipeline(&format!("paged_attn_{hd}"), &spv)?;
            paged_attn.insert(hd, pipe);
        }

        let spv_embed = emit_spv_embed(); add_spv(&spv_embed);
        let spv_pos = emit_spv_pos_embed_add(); add_spv(&spv_pos);
        let spv_rms = emit_spv_rmsnorm(); add_spv(&spv_rms);
        let spv_ln = emit_spv_layernorm(); add_spv(&spv_ln);
        let spv_rope = emit_spv_rope(); add_spv(&spv_rope);
        let spv_kv = emit_spv_kv_write(); add_spv(&spv_kv);
        let spv_gact = emit_spv_gated_act(); add_spv(&spv_gact);
        let spv_eact = emit_spv_elem_act(); add_spv(&spv_eact);
        let spv_add = emit_spv_residual_add(); add_spv(&spv_add);
        let spv_escale = emit_spv_elem_scale(); add_spv(&spv_escale);
        let spv_cslice = emit_spv_copy_slice(); add_spv(&spv_cslice);
        let spv_scap = emit_spv_logit_softcap(); add_spv(&spv_scap);
        let spv_fres = emit_spv_fused_res_rmsnorm(); add_spv(&spv_fres);
        let spv_fgq1 = emit_spv_fused_gate_up_swiglu_q4(1); add_spv(&spv_fgq1);
        let spv_fgq4 = emit_spv_fused_gate_up_swiglu_q4(4); add_spv(&spv_fgq4);
        let spv_fgb1 = emit_spv_fused_gate_up_swiglu_bf16(1); add_spv(&spv_fgb1);
        let spv_fgb4 = emit_spv_fused_gate_up_swiglu_bf16(4); add_spv(&spv_fgb4);
        let spv_gq4 = emit_spv_q4_gemm_batched(4); add_spv(&spv_gq4);
        let spv_gq8 = emit_spv_q4_gemm_batched(8); add_spv(&spv_gq8);
        let spv_gb4 = emit_spv_bf16_gemm_batched(4); add_spv(&spv_gb4);
        let spv_gb8 = emit_spv_bf16_gemm_batched(8); add_spv(&spv_gb8);
        let spv_moer = emit_spv_moe_router(); add_spv(&spv_moer);
        let spv_moeguq = emit_spv_moe_gate_up_act_q4(); add_spv(&spv_moeguq);
        let spv_moedq = emit_spv_moe_down_reduce_q4(); add_spv(&spv_moedq);
        let spv_moegub = emit_spv_moe_gate_up_act_bf16(); add_spv(&spv_moegub);
        let spv_moedb = emit_spv_moe_down_reduce_bf16(); add_spv(&spv_moedb);
        let spv_am1 = emit_spv_argmax_stage1(); add_spv(&spv_am1);
        let spv_am2 = emit_spv_argmax_stage2(); add_spv(&spv_am2);

        let mut bf16_gemv = Vec::new();
        for cfg in vulkan_gemv_candidates(QuantMode::Bf16) {
            let spv = emit_spv_bf16_gemv(cfg); add_spv(&spv);
            bf16_gemv.push((cfg, self.build_pipeline(cfg.name, &spv)?));
        }
        let mut q4_gemv = Vec::new();
        for cfg in vulkan_gemv_candidates(QuantMode::Int4) {
            let spv = emit_spv_q4_gemv(cfg); add_spv(&spv);
            q4_gemv.push((cfg, self.build_pipeline(cfg.name, &spv)?));
        }

        self.pipelines = Some(VkPipelines {
            embed: self.build_pipeline("embed", &spv_embed)?,
            pos_embed_add: self.build_pipeline("pos_embed_add", &spv_pos)?,
            rmsnorm: self.build_pipeline("rmsnorm", &spv_rms)?,
            layernorm: self.build_pipeline("layernorm", &spv_ln)?,
            rope: self.build_pipeline("rope", &spv_rope)?,
            kv_write: self.build_pipeline("kv_write", &spv_kv)?,
            paged_attn,
            gated_act: self.build_pipeline("gated_act", &spv_gact)?,
            elem_act: self.build_pipeline("elem_act", &spv_eact)?,
            residual_add: self.build_pipeline("residual_add", &spv_add)?,
            elem_scale: self.build_pipeline("elem_scale", &spv_escale)?,
            copy_slice: self.build_pipeline("copy_slice", &spv_cslice)?,
            logit_softcap: self.build_pipeline("logit_softcap", &spv_scap)?,
            fused_res_rmsnorm: self.build_pipeline("fused_res_rmsnorm", &spv_fres)?,
            fused_gus_q4_bt1: self.build_pipeline("fused_gus_q4_bt1", &spv_fgq1)?,
            fused_gus_q4_bt4: self.build_pipeline("fused_gus_q4_bt4", &spv_fgq4)?,
            fused_gus_bf16_bt1: self.build_pipeline("fused_gus_bf16_bt1", &spv_fgb1)?,
            fused_gus_bf16_bt4: self.build_pipeline("fused_gus_bf16_bt4", &spv_fgb4)?,
            gemm_q4_bt4: self.build_pipeline("gemm_q4_bt4", &spv_gq4)?,
            gemm_q4_bt8: self.build_pipeline("gemm_q4_bt8", &spv_gq8)?,
            gemm_bf16_bt4: self.build_pipeline("gemm_bf16_bt4", &spv_gb4)?,
            gemm_bf16_bt8: self.build_pipeline("gemm_bf16_bt8", &spv_gb8)?,
            moe_router: self.build_pipeline("moe_router", &spv_moer)?,
            moe_gu_q4: self.build_pipeline("moe_gu_q4", &spv_moeguq)?,
            moe_down_q4: self.build_pipeline("moe_down_q4", &spv_moedq)?,
            moe_gu_bf16: self.build_pipeline("moe_gu_bf16", &spv_moegub)?,
            moe_down_bf16: self.build_pipeline("moe_down_bf16", &spv_moedb)?,
            argmax_stage1: self.build_pipeline("argmax_stage1", &spv_am1)?,
            argmax_stage2: self.build_pipeline("argmax_stage2", &spv_am2)?,
            bf16_gemv,
            q4_gemv,
        });
        Ok((total_bytes, "synthesized_core.spv", t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn gemv_candidates(&self, quant: QuantMode) -> Vec<GemvConfig> { vulkan_gemv_candidates(quant) }

    fn set_active_gemv(&mut self, wide_cfg: GemvConfig, narrow_cfg: GemvConfig) -> Result<(), String> {
        self.wide_gemv = Some(wide_cfg);
        self.narrow_gemv = Some(narrow_cfg);
        Ok(())
    }

    fn run_and_time_gemv(&self, cfg: GemvConfig, out: GpuBuf, x: GpuBuf, w: WeightRef, bias: Option<GpuBuf>, out_dim: u32, in_dim: u32, iters: usize) -> Result<f32, String> {
        let pipes = self.pipelines.as_ref().ok_or("Pipelines not compiled")?;
        let d = self.dummy_buf;
        let bb = bias.map(|b| self.buffers[b].buffer).unwrap_or(d);
        let has_bias = if bias.is_some() { 1 } else { 0 };
        let (pipe, key) = match w {
            WeightRef::Q4 { qs, scales } => (
                pipes.q4_gemv[cfg.id].1,
                [self.buffers[out].buffer, self.buffers[x].buffer, self.buffers[qs].buffer, self.buffers[scales].buffer, bb, d],
            ),
            WeightRef::Bf16(wb) => (
                pipes.bf16_gemv[cfg.id].1,
                [self.buffers[out].buffer, self.buffers[x].buffer, self.buffers[wb].buffer, bb, d, d],
            ),
        };
        let ds = self.get_or_create_ds(key)?;
        let pc = [out_dim, in_dim, has_bias, 0, 0, 0, 0, 0];
        let rpw = cfg.rows_per_wg();
        let grid_x = (out_dim + rpw - 1) / rpw;

        unsafe {
            vk_check((self.fns.vkResetCommandBuffer)(self.util_cmd, 0), "vkResetCommandBuffer")?;
            let bi = VkCommandBufferBeginInfo { sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(), flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ptr::null() };
            vk_check((self.fns.vkBeginCommandBuffer)(self.util_cmd, &bi), "vkBeginCommandBuffer")?;
            (self.fns.vkCmdBindPipeline)(self.util_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (self.fns.vkCmdBindDescriptorSets)(self.util_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_layout, 0, 1, &ds, 0, ptr::null());
            (self.fns.vkCmdPushConstants)(self.util_cmd, self.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.as_ptr() as *const c_void);
            for _ in 0..iters {
                (self.fns.vkCmdDispatch)(self.util_cmd, grid_x.max(1), 1, 1);
                self.emit_barrier(self.util_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            vk_check((self.fns.vkEndCommandBuffer)(self.util_cmd), "vkEndCommandBuffer")?;
        }
        let t0 = Instant::now();
        self.submit_and_wait(self.util_cmd)?;
        Ok((t0.elapsed().as_secs_f64() * 1000.0) as f32 / (iters as f32))
    }

    fn compile_execution_plan(&mut self, layer_ops: &[CompiledOp], head_ops: &[CompiledOp], argmax_buf: GpuBuf) -> Result<String, String> {
        self.layer_ops = layer_ops.to_vec();
        self.head_ops = head_ops.to_vec();
        self.argmax_out_buf = self.buffers[argmax_buf].buffer;
        self.cmd_cache.clear();

        let cb1 = self.alloc_reusable_cmd()?;
        let barriers = self.record_batch_cmd(cb1, 1, 0, 1, true)?;
        self.cmd_cache.insert((1, 0, 1), cb1);
        let ds_count = self.ds_cache.lock().unwrap().len();
        let total_ops = self.layer_ops.len() + self.head_ops.len() + 1;
        Ok(format!("vk-static-cmd-batched(ds={ds_count},barriers={barriers}/{total_ops})"))
    }

    fn run_batch(&mut self, meta: &[BatchTokenMeta], head_src_row: u32, head_count: u32) -> Result<Vec<u32>, String> {
        let b = meta.len() as u32;
        if b == 0 { return Ok(Vec::new()); }
        unsafe {
            ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, self.staging_ptr, meta.len() * 16);
        }
        let key = (b, head_src_row, head_count);
        let cmd = if let Some(&c) = self.cmd_cache.get(&key) {
            c
        } else if self.cmd_cache.len() < MAX_CACHED_CMDS {
            let c = self.alloc_reusable_cmd()?;
            let _ = self.record_batch_cmd(c, b, head_src_row, head_count, true)?;
            self.cmd_cache.insert(key, c);
            c
        } else {
            let _ = self.record_batch_cmd(self.dynamic_cmd, b, head_src_row, head_count, false)?;
            self.dynamic_cmd
        };
        self.submit_and_wait(cmd)?;
        if head_count > 0 {
            let mut out_bytes = vec![0u8; (head_count as usize) * 4];
            unsafe {
                ptr::copy_nonoverlapping(self.staging_ptr.add(RESULT_STAGING_OFF), out_bytes.as_mut_ptr(), out_bytes.len());
            }
            Ok(out_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        } else {
            Ok(Vec::new())
        }
    }

    fn run_ops_slice(&mut self, ops: &[CompiledOp], meta: &[BatchTokenMeta]) -> Result<(), String> {
        let b = meta.len() as u32;
        if b == 0 {
            return Ok(());
        }
        unsafe {
            ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, self.staging_ptr, meta.len() * 16);
            vk_check((self.fns.vkResetCommandBuffer)(self.dynamic_cmd, 0), "vkResetCommandBuffer(slice)")?;
            let bi = VkCommandBufferBeginInfo {
                sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, pNext: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, pInheritanceInfo: ptr::null(),
            };
            vk_check((self.fns.vkBeginCommandBuffer)(self.dynamic_cmd, &bi), "vkBeginCommandBuffer(slice)")?;
            let cp_meta = VkBufferCopy { srcOffset: 0, dstOffset: 0, size: (b as u64) * 16 };
            (self.fns.vkCmdCopyBuffer)(self.dynamic_cmd, self.staging_buf, self.meta_buf, 1, &cp_meta);
            self.emit_barrier(self.dynamic_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        let mut dirty_writes: Vec<VkBuffer> = Vec::with_capacity(16);
        let mut last_pipe: VkPipeline = 0;
        let mut barriers_emitted: usize = 0;
        for op in ops {
            self.record_op_smart(self.dynamic_cmd, op, b, 0, &mut dirty_writes, &mut last_pipe, &mut barriers_emitted)?;
        }
        unsafe {
            vk_check((self.fns.vkEndCommandBuffer)(self.dynamic_cmd), "vkEndCommandBuffer(slice)")?;
        }
        self.submit_and_wait(self.dynamic_cmd)
    }
}
