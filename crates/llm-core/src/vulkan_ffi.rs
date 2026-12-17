//! Raw Vulkan FFI declarations and symbol loading (dlopen, no crate).
#![allow(non_snake_case, clippy::too_many_arguments, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CString};
use std::mem::transmute_copy;

pub(crate) const VK_SUCCESS: i32 = 0;
pub(crate) const STORAGE_BUFFER: u32 = 7;
pub(crate) const BUFFER_USAGE_TRANSFER_SRC: u32 = 0x1;
pub(crate) const BUFFER_USAGE_TRANSFER_DST: u32 = 0x2;
pub(crate) const BUFFER_USAGE_STORAGE_BUFFER: u32 = 0x20;
pub(crate) const MEMORY_DEVICE_LOCAL: u32 = 0x1;
pub(crate) const MEMORY_HOST_VISIBLE: u32 = 0x2;
pub(crate) const MEMORY_HOST_COHERENT: u32 = 0x4;
pub(crate) const QUEUE_COMPUTE: u32 = 0x2;
pub(crate) const SHADER_COMPUTE: u32 = 0x20;
pub(crate) const PIPELINE_COMPUTE: u32 = 1;
pub(crate) const CMD_POOL_RESET: u32 = 0x2;
pub(crate) const CMD_ONE_TIME_SUBMIT: u32 = 1;

extern "C" {
    pub(crate) fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    pub(crate) fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkApplicationInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) p_app_name: *const c_char,
    pub(crate) app_version: u32,
    pub(crate) engine_name: *const c_char,
    pub(crate) engine_version: u32,
    pub(crate) api_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkInstanceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) _pad2: u32,
    pub(crate) p_application_info: *const VkApplicationInfo,
    pub(crate) enabled_layer_count: u32,
    pub(crate) pp_enabled_layer_names: *const *const c_char,
    pub(crate) enabled_extension_count: u32,
    pub(crate) pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDeviceQueueCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) queue_family_index: u32,
    pub(crate) queue_count: u32,
    pub(crate) p_queue_priorities: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDeviceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) queue_create_info_count: u32,
    pub(crate) p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub(crate) enabled_layer_count: u32,
    pub(crate) pp_enabled_layer_names: *const *const c_char,
    pub(crate) enabled_extension_count: u32,
    pub(crate) pp_enabled_extension_names: *const *const c_char,
    pub(crate) p_enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkQueueFamilyProperties {
    pub(crate) queue_flags: u32,
    pub(crate) queue_count: u32,
    pub(crate) timestamp_valid_bits: u32,
    pub(crate) min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryType {
    pub(crate) property_flags: u32,
    pub(crate) heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryHeap {
    pub(crate) size: u64,
    pub(crate) flags: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPhysicalDeviceMemoryProperties {
    pub(crate) memory_type_count: u32,
    pub(crate) memory_types: [VkMemoryType; 32],
    pub(crate) memory_heap_count: u32,
    pub(crate) memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryRequirements {
    pub(crate) size: u64,
    pub(crate) alignment: u64,
    pub(crate) memory_type_bits: u32,
    pub(crate) _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkBufferCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) _pad2: u32,
    pub(crate) size: u64,
    pub(crate) usage: u32,
    pub(crate) sharing_mode: u32,
    pub(crate) queue_family_index_count: u32,
    pub(crate) p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkMemoryAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) allocation_size: u64,
    pub(crate) memory_type_index: u32,
    pub(crate) _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkBufferCopy {
    pub(crate) src_offset: u64,
    pub(crate) dst_offset: u64,
    pub(crate) size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkShaderModuleCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) _pad2: u32,
    pub(crate) code_size: usize,
    pub(crate) p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorSetLayoutBinding {
    pub(crate) binding: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) stage_flags: u32,
    pub(crate) p_immutable_samplers: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorSetLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) binding_count: u32,
    pub(crate) p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPushConstantRange {
    pub(crate) stage_flags: u32,
    pub(crate) offset: u32,
    pub(crate) size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPipelineLayoutCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) set_layout_count: u32,
    pub(crate) p_set_layouts: *const *mut c_void,
    pub(crate) push_constant_range_count: u32,
    pub(crate) p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkPipelineShaderStageCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) stage: u32,
    pub(crate) module: *mut c_void,
    pub(crate) p_name: *const c_char,
    pub(crate) p_specialization_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkComputePipelineCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) stage: VkPipelineShaderStageCreateInfo,
    pub(crate) layout: *mut c_void,
    pub(crate) base_pipeline_handle: *mut c_void,
    pub(crate) base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorPoolSize {
    pub(crate) ty: u32,
    pub(crate) descriptor_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) max_sets: u32,
    pub(crate) pool_size_count: u32,
    pub(crate) p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorSetAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) descriptor_pool: *mut c_void,
    pub(crate) descriptor_set_count: u32,
    pub(crate) p_set_layouts: *const *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkDescriptorBufferInfo {
    pub(crate) buffer: *mut c_void,
    pub(crate) offset: u64,
    pub(crate) range: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkWriteDescriptorSet {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) dst_set: *mut c_void,
    pub(crate) dst_binding: u32,
    pub(crate) dst_array_element: u32,
    pub(crate) descriptor_count: u32,
    pub(crate) descriptor_type: u32,
    pub(crate) p_image_info: *const c_void,
    pub(crate) p_buffer_info: *const VkDescriptorBufferInfo,
    pub(crate) p_texel_buffer_view: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkCommandPoolCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) queue_family_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkCommandBufferAllocateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) command_pool: *mut c_void,
    pub(crate) level: u32,
    pub(crate) command_buffer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkCommandBufferBeginInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) p_inheritance_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkSubmitInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) wait_semaphore_count: u32,
    pub(crate) p_wait_semaphores: *const *mut c_void,
    pub(crate) p_wait_dst_stage_mask: *const u32,
    pub(crate) command_buffer_count: u32,
    pub(crate) p_command_buffers: *const *mut c_void,
    pub(crate) signal_semaphore_count: u32,
    pub(crate) p_signal_semaphores: *const *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VkFenceCreateInfo {
    pub(crate) s_type: u32,
    pub(crate) _pad: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) flags: u32,
    pub(crate) _pad2: u32,
}

pub(crate) type R = i32;

#[derive(Clone, Copy)]
pub(crate) struct Api {
    pub(crate) create_instance:
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> R,
    pub(crate) enumerate_physical_devices:
        unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> R,
    pub(crate) get_properties: unsafe extern "C" fn(*mut c_void, *mut c_void),
    pub(crate) get_queue_families:
        unsafe extern "C" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties),
    pub(crate) get_memory_properties:
        unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties),
    pub(crate) create_device: unsafe extern "C" fn(
        *mut c_void,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) get_queue: unsafe extern "C" fn(*mut c_void, u32, u32, *mut *mut c_void),
    pub(crate) create_buffer: unsafe extern "C" fn(
        *mut c_void,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) get_buffer_reqs:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut VkMemoryRequirements),
    pub(crate) allocate_memory: unsafe extern "C" fn(
        *mut c_void,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) bind_buffer: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, u64) -> R,
    pub(crate) map_memory:
        unsafe extern "C" fn(*mut c_void, *mut c_void, u64, u64, u32, *mut *mut c_void) -> R,
    pub(crate) destroy_buffer: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void),
    pub(crate) free_memory: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void),
    pub(crate) create_shader: unsafe extern "C" fn(
        *mut c_void,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) create_dsl: unsafe extern "C" fn(
        *mut c_void,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) create_pl: unsafe extern "C" fn(
        *mut c_void,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) create_pipelines: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) create_dp: unsafe extern "C" fn(
        *mut c_void,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) allocate_ds: unsafe extern "C" fn(
        *mut c_void,
        *const VkDescriptorSetAllocateInfo,
        *mut *mut c_void,
    ) -> R,
    pub(crate) update_ds:
        unsafe extern "C" fn(*mut c_void, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    pub(crate) create_cp: unsafe extern "C" fn(
        *mut c_void,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) allocate_cb: unsafe extern "C" fn(
        *mut c_void,
        *const VkCommandBufferAllocateInfo,
        *mut *mut c_void,
    ) -> R,
    pub(crate) begin_cb: unsafe extern "C" fn(*mut c_void, *const VkCommandBufferBeginInfo) -> R,
    pub(crate) end_cb: unsafe extern "C" fn(*mut c_void) -> R,
    pub(crate) reset_cb: unsafe extern "C" fn(*mut c_void, u32) -> R,
    pub(crate) bind_pipeline: unsafe extern "C" fn(*mut c_void, u32, *mut c_void),
    pub(crate) bind_ds: unsafe extern "C" fn(
        *mut c_void,
        u32,
        *mut c_void,
        u32,
        u32,
        *const *mut c_void,
        u32,
        *const u32,
    ),
    pub(crate) push_constants:
        unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, *const c_void),
    pub(crate) dispatch: unsafe extern "C" fn(*mut c_void, u32, u32, u32),
    pub(crate) copy_buffer:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, u32, *const VkBufferCopy),
    pub(crate) create_fence: unsafe extern "C" fn(
        *mut c_void,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> R,
    pub(crate) wait_fences:
        unsafe extern "C" fn(*mut c_void, u32, *const *mut c_void, u32, u64) -> R,
    pub(crate) reset_fences: unsafe extern "C" fn(*mut c_void, u32, *const *mut c_void) -> R,
    pub(crate) submit:
        unsafe extern "C" fn(*mut c_void, u32, *const VkSubmitInfo, *mut c_void) -> R,
}

pub(crate) unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|_| format!("nul in symbol {name}"))?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(transmute_copy(&p))
}

pub(crate) unsafe fn load_api(lib: *mut c_void) -> Result<Api, String> {
    Ok(Api {
        create_instance: load_sym(lib, "vkCreateInstance")?,
        enumerate_physical_devices: load_sym(lib, "vkEnumeratePhysicalDevices")?,
        get_properties: load_sym(lib, "vkGetPhysicalDeviceProperties")?,
        get_queue_families: load_sym(lib, "vkGetPhysicalDeviceQueueFamilyProperties")?,
        get_memory_properties: load_sym(lib, "vkGetPhysicalDeviceMemoryProperties")?,
        create_device: load_sym(lib, "vkCreateDevice")?,
        get_queue: load_sym(lib, "vkGetDeviceQueue")?,
        create_buffer: load_sym(lib, "vkCreateBuffer")?,
        get_buffer_reqs: load_sym(lib, "vkGetBufferMemoryRequirements")?,
        allocate_memory: load_sym(lib, "vkAllocateMemory")?,
        bind_buffer: load_sym(lib, "vkBindBufferMemory")?,
        map_memory: load_sym(lib, "vkMapMemory")?,
        destroy_buffer: load_sym(lib, "vkDestroyBuffer")?,
        free_memory: load_sym(lib, "vkFreeMemory")?,
        create_shader: load_sym(lib, "vkCreateShaderModule")?,
        create_dsl: load_sym(lib, "vkCreateDescriptorSetLayout")?,
        create_pl: load_sym(lib, "vkCreatePipelineLayout")?,
        create_pipelines: load_sym(lib, "vkCreateComputePipelines")?,
        create_dp: load_sym(lib, "vkCreateDescriptorPool")?,
        allocate_ds: load_sym(lib, "vkAllocateDescriptorSets")?,
        update_ds: load_sym(lib, "vkUpdateDescriptorSets")?,
        create_cp: load_sym(lib, "vkCreateCommandPool")?,
        allocate_cb: load_sym(lib, "vkAllocateCommandBuffers")?,
        begin_cb: load_sym(lib, "vkBeginCommandBuffer")?,
        end_cb: load_sym(lib, "vkEndCommandBuffer")?,
        reset_cb: load_sym(lib, "vkResetCommandBuffer")?,
        bind_pipeline: load_sym(lib, "vkCmdBindPipeline")?,
        bind_ds: load_sym(lib, "vkCmdBindDescriptorSets")?,
        push_constants: load_sym(lib, "vkCmdPushConstants")?,
        dispatch: load_sym(lib, "vkCmdDispatch")?,
        copy_buffer: load_sym(lib, "vkCmdCopyBuffer")?,
        create_fence: load_sym(lib, "vkCreateFence")?,
        wait_fences: load_sym(lib, "vkWaitForFences")?,
        reset_fences: load_sym(lib, "vkResetFences")?,
        submit: load_sym(lib, "vkQueueSubmit")?,
    })
}
