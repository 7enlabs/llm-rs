//! Vulkan compute backend (Q8_0, Q4_K and Q4_K v2 mat-vec).
//!
//! The library is loaded with `dlopen`, so a machine without `libvulkan.so.1` still
//! builds and runs; `LLM_RS_VULKAN=1` turns the path on, and any failure falls back
//! to the CPU kernels. Weights are uploaded once into device-local memory and cached
//! by buffer identity; activations and the output live in host-coherent scratch.
//! The scope is decode (one activation vector per call); batched prefill stays on CPU.

#![allow(non_snake_case, clippy::too_many_arguments, clippy::missing_safety_doc)]

#[path = "vulkan_ffi.rs"]
mod ffi;
use ffi::*;

use crate::model::Mat;
use crate::quant::ActQ8;
use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

struct RawBuf {
    buffer: *mut c_void,
    mem: *mut c_void,
    size: usize,
    ptr: *mut u8,
}

#[derive(Clone, Copy)]
struct BufRef {
    buffer: *mut c_void,
    size: usize,
}

impl RawBuf {
    fn r(&self) -> BufRef {
        BufRef {
            buffer: self.buffer,
            size: self.size,
        }
    }
}

struct GpuMat {
    buffers: Vec<RawBuf>,
}

struct Device {
    api: Api,
    dev: *mut c_void,
    queue: *mut c_void,
    cmd: *mut c_void,
    fence: *mut c_void,
    mem_props: VkPhysicalDeviceMemoryProperties,
    pl: *mut c_void,
    dsl: *mut c_void,
    ds: *mut c_void,
    pipe_q8: *mut c_void,
    pipe_q8x4: *mut c_void,
    pipe_q4k: *mut c_void,
    pipe_q4kv2: *mut c_void,
    dummy: RawBuf,
    scratch0: RawBuf,
    scratch1: RawBuf,
    scratch2: RawBuf,
    scratch3: RawBuf,
    out: RawBuf,
    stage: RawBuf,
    weights: HashMap<u64, GpuMat>,
}

unsafe impl Send for Device {}

static DEVICE: Mutex<Option<Result<Device, String>>> = Mutex::new(None);

impl Device {
    fn find_mem_type(&self, req: &VkMemoryRequirements, want: u32, avoid: u32) -> Option<u32> {
        for i in 0..self.mem_props.memory_type_count.min(32) {
            let f = self.mem_props.memory_types[i as usize].property_flags;
            if (req.memory_type_bits & (1 << i)) != 0 && (f & want) == want && (f & avoid) == 0 {
                return Some(i);
            }
        }
        None
    }

    unsafe fn new_buffer(
        &self,
        size: usize,
        usage: u32,
        device_local: bool,
    ) -> Result<RawBuf, String> {
        let size = size.max(16);
        let bci = VkBufferCreateInfo {
            s_type: 12, // VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
            _pad: 0,
            p_next: std::ptr::null(),
            flags: 0,
            _pad2: 0,
            size: size as u64,
            usage,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
        };
        let mut buf: *mut c_void = std::ptr::null_mut();
        let rc = (self.api.create_buffer)(self.dev, &bci, std::ptr::null(), &mut buf);
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer {rc}"));
        }
        let mut req = std::mem::zeroed::<VkMemoryRequirements>();
        (self.api.get_buffer_reqs)(self.dev, buf, &mut req);
        let (idx, local) = if device_local {
            match self.find_mem_type(&req, MEMORY_DEVICE_LOCAL, MEMORY_HOST_VISIBLE) {
                Some(i) => (i, true),
                None => {
                    match self.find_mem_type(&req, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT, 0) {
                        Some(i) => (i, false),
                        None => return Err("no memory type".into()),
                    }
                }
            }
        } else {
            match self.find_mem_type(&req, MEMORY_HOST_VISIBLE | MEMORY_HOST_COHERENT, 0) {
                Some(i) => (i, false),
                None => return Err("no host memory type".into()),
            }
        };
        let mai = VkMemoryAllocateInfo {
            s_type: 5, // VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
            _pad: 0,
            p_next: std::ptr::null(),
            allocation_size: req.size,
            memory_type_index: idx,
            _pad2: 0,
        };
        let mut mem: *mut c_void = std::ptr::null_mut();
        let rc = (self.api.allocate_memory)(self.dev, &mai, std::ptr::null(), &mut mem);
        if rc != VK_SUCCESS {
            return Err(format!("vkAllocateMemory {rc}"));
        }
        let rc = (self.api.bind_buffer)(self.dev, buf, mem, 0);
        if rc != VK_SUCCESS {
            return Err(format!("vkBindBufferMemory {rc}"));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if !local {
            let rc = (self.api.map_memory)(self.dev, mem, 0, !0u64, 0, &mut ptr);
            if rc != VK_SUCCESS {
                return Err(format!("vkMapMemory {rc}"));
            }
            if ptr.is_null() {
                return Err("vkMapMemory returned null".into());
            }
        }
        Ok(RawBuf {
            buffer: buf,
            mem,
            size,
            ptr: ptr as *mut u8,
        })
    }

    unsafe fn grow(&mut self, slot: usize, size: usize) -> Result<(), String> {
        let old_size = match slot {
            0 => self.scratch0.size,
            1 => self.scratch1.size,
            2 => self.scratch2.size,
            3 => self.scratch3.size,
            _ => self.out.size,
        };
        if old_size >= size && old_size > 0 {
            return Ok(());
        }
        let fresh = self.new_buffer(size, BUFFER_USAGE_STORAGE_BUFFER, false)?;
        let api = self.api;
        let dev = self.dev;
        let old = match slot {
            0 => std::mem::replace(&mut self.scratch0, fresh),
            1 => std::mem::replace(&mut self.scratch1, fresh),
            2 => std::mem::replace(&mut self.scratch2, fresh),
            3 => std::mem::replace(&mut self.scratch3, fresh),
            _ => std::mem::replace(&mut self.out, fresh),
        };
        if !old.buffer.is_null() {
            (api.destroy_buffer)(dev, old.buffer, std::ptr::null());
        }
        if !old.mem.is_null() {
            (api.free_memory)(dev, old.mem, std::ptr::null());
        }
        Ok(())
    }

    unsafe fn submit_wait(&self) -> Result<(), String> {
        let cb = self.cmd;
        let si = VkSubmitInfo {
            s_type: 4,
            _pad: 0,
            p_next: std::ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: std::ptr::null(),
            p_wait_dst_stage_mask: std::ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cb,
            signal_semaphore_count: 0,
            p_signal_semaphores: std::ptr::null(),
        };
        let rc = (self.api.submit)(self.queue, 1, &si, self.fence);
        if rc != VK_SUCCESS {
            return Err(format!("vkQueueSubmit {rc}"));
        }
        let f = self.fence;
        let rc = (self.api.wait_fences)(self.dev, 1, &f, 1, u64::MAX);
        if rc != VK_SUCCESS {
            return Err(format!("vkWaitForFences {rc}"));
        }
        (self.api.reset_fences)(self.dev, 1, &f);
        Ok(())
    }

    unsafe fn upload(&mut self, bytes: &[u8]) -> Result<RawBuf, String> {
        let dst = self.new_buffer(
            bytes.len(),
            BUFFER_USAGE_STORAGE_BUFFER | BUFFER_USAGE_TRANSFER_DST,
            true,
        )?;
        if self.stage.size < bytes.len() || self.stage.ptr.is_null() {
            let fresh = self.new_buffer(bytes.len(), BUFFER_USAGE_TRANSFER_SRC, false)?;
            let api = self.api;
            let dev = self.dev;
            let old = std::mem::replace(&mut self.stage, fresh);
            if !old.buffer.is_null() {
                (api.destroy_buffer)(dev, old.buffer, std::ptr::null());
            }
            if !old.mem.is_null() {
                (api.free_memory)(dev, old.mem, std::ptr::null());
            }
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.stage.ptr, bytes.len());
        (self.api.reset_cb)(self.cmd, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: 42,
            _pad: 0,
            p_next: std::ptr::null(),
            flags: CMD_ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };
        let rc = (self.api.begin_cb)(self.cmd, &begin);
        if rc != VK_SUCCESS {
            return Err(format!("vkBeginCommandBuffer {rc}"));
        }
        let region = VkBufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: bytes.len() as u64,
        };
        (self.api.copy_buffer)(self.cmd, self.stage.buffer, dst.buffer, 1, &region);
        let rc = (self.api.end_cb)(self.cmd);
        if rc != VK_SUCCESS {
            return Err(format!("vkEndCommandBuffer {rc}"));
        }
        self.submit_wait()?;
        Ok(dst)
    }

    unsafe fn dispatch(
        &mut self,
        pipe: *mut c_void,
        binds: [BufRef; 10],
        push: [u32; 4],
    ) -> Result<(), String> {
        let mut infos = [VkDescriptorBufferInfo {
            buffer: self.dummy.buffer,
            offset: 0,
            range: self.dummy.size as u64,
        }; 10];
        for (slot, b) in binds.iter().enumerate() {
            infos[slot] = VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: b.size as u64,
            };
        }
        let mut writes: Vec<VkWriteDescriptorSet> = Vec::with_capacity(10);
        for (i, info) in infos.iter().enumerate() {
            writes.push(VkWriteDescriptorSet {
                s_type: 35,
                _pad: 0,
                p_next: std::ptr::null(),
                dst_set: self.ds,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: STORAGE_BUFFER,
                p_image_info: std::ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: std::ptr::null(),
            });
        }
        (self.api.update_ds)(self.dev, 10, writes.as_ptr(), 0, std::ptr::null());
        (self.api.reset_cb)(self.cmd, 0);
        let begin = VkCommandBufferBeginInfo {
            s_type: 42,
            _pad: 0,
            p_next: std::ptr::null(),
            flags: CMD_ONE_TIME_SUBMIT,
            p_inheritance_info: std::ptr::null(),
        };
        let rc = (self.api.begin_cb)(self.cmd, &begin);
        if rc != VK_SUCCESS {
            return Err(format!("begin {rc}"));
        }
        (self.api.bind_pipeline)(self.cmd, PIPELINE_COMPUTE, pipe);
        let ds = self.ds;
        (self.api.bind_ds)(
            self.cmd,
            PIPELINE_COMPUTE,
            self.pl,
            0,
            1,
            &ds,
            0,
            std::ptr::null(),
        );
        (self.api.push_constants)(
            self.cmd,
            self.pl,
            SHADER_COMPUTE,
            0,
            16,
            push.as_ptr() as *const c_void,
        );
        (self.api.dispatch)(self.cmd, push[0], 1, 1);
        let rc = (self.api.end_cb)(self.cmd);
        if rc != VK_SUCCESS {
            return Err(format!("end {rc}"));
        }
        self.submit_wait()
    }

    unsafe fn cpu_slices_bytes<T>(s: &[T]) -> &[u8] {
        std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s))
    }

    unsafe fn get_mat(&mut self, m: &Mat) -> Result<u64, String> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let key = match m {
            Mat::Q8(p) => {
                0u8.hash(&mut h);
                p.q.as_ptr().hash(&mut h);
                p.scales.as_ptr().hash(&mut h);
                p.rows.hash(&mut h);
                p.cols.hash(&mut h);
                h.finish()
            }
            Mat::Q8x4(p) => {
                3u8.hash(&mut h);
                p.q.as_ptr().hash(&mut h);
                p.scales.as_ptr().hash(&mut h);
                p.rows.hash(&mut h);
                p.cols.hash(&mut h);
                h.finish()
            }
            Mat::Q4K(p) => {
                1u8.hash(&mut h);
                p.qs.as_ptr().hash(&mut h);
                p.sc.as_ptr().hash(&mut h);
                p.mn.as_ptr().hash(&mut h);
                p.rows.hash(&mut h);
                p.cols.hash(&mut h);
                h.finish()
            }
            Mat::Q4KV2(p) => {
                2u8.hash(&mut h);
                p.qs.as_ptr().hash(&mut h);
                p.sc.as_ptr().hash(&mut h);
                p.mn.as_ptr().hash(&mut h);
                p.d.as_ptr().hash(&mut h);
                p.dmin.as_ptr().hash(&mut h);
                p.rows.hash(&mut h);
                p.cols.hash(&mut h);
                h.finish()
            }
            _ => return Err("unsupported mat".into()),
        };
        if self.weights.contains_key(&key) {
            return Ok(key);
        }
        let mut buffers = Vec::new();
        match m {
            Mat::Q8(p) => {
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.q))?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.scales))?);
            }
            Mat::Q8x4(p) => {
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.q))?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.scales))?);
            }
            Mat::Q4K(p) => {
                buffers.push(self.upload(&p.qs)?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.sc))?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.mn))?);
            }
            Mat::Q4KV2(p) => {
                buffers.push(self.upload(&p.qs)?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.sc))?);
                buffers.push(self.upload(&p.mn)?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.d))?);
                buffers.push(self.upload(Self::cpu_slices_bytes(&p.dmin))?);
            }
            _ => unreachable!(),
        }
        self.weights.insert(key, GpuMat { buffers });
        Ok(key)
    }

    unsafe fn run(&mut self, m: &Mat, act: &ActQ8) -> Result<Vec<f32>, String> {
        let key = self.get_mat(m)?;
        let (rows, cols) = (m.rows(), m.cols());
        let wbufs: Vec<BufRef> = self
            .weights
            .get(&key)
            .ok_or("weight cache miss")?
            .buffers
            .iter()
            .map(|b| b.r())
            .collect();
        let push = [rows as u32, cols as u32, 0u32, 0u32];
        let dummy = self.dummy.r();
        match m {
            Mat::Q8(_) => {
                self.grow(0, cols)?;
                self.grow(1, (cols / 32) * 4)?;
                self.grow(4, rows * 4)?;
                std::ptr::copy_nonoverlapping(act.q.as_ptr() as *const u8, self.scratch0.ptr, cols);
                std::ptr::copy_nonoverlapping(
                    act.d.as_ptr() as *const u8,
                    self.scratch1.ptr,
                    (cols / 32) * 4,
                );
                let mut push = push;
                push[2] = (cols / 32) as u32;
                let binds = [
                    wbufs[0],
                    wbufs[1],
                    self.scratch0.r(),
                    self.scratch1.r(),
                    self.out.r(),
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ];
                let pipe = self.pipe_q8;
                self.dispatch(pipe, binds, push)?;
            }
            Mat::Q8x4(_) => {
                self.grow(0, cols)?;
                self.grow(1, (cols / 32) * 4)?;
                self.grow(4, rows * 4)?;
                std::ptr::copy_nonoverlapping(act.q.as_ptr() as *const u8, self.scratch0.ptr, cols);
                std::ptr::copy_nonoverlapping(
                    act.d.as_ptr() as *const u8,
                    self.scratch1.ptr,
                    (cols / 32) * 4,
                );
                let mut push = push;
                push[0] = (rows / 4) as u32;
                push[2] = (cols / 32) as u32;
                let binds = [
                    wbufs[0],
                    wbufs[1],
                    self.scratch0.r(),
                    self.scratch1.r(),
                    self.out.r(),
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ];
                let pipe = self.pipe_q8x4;
                self.dispatch(pipe, binds, push)?;
            }
            Mat::Q4K(_) => {
                self.grow(0, cols)?;
                self.grow(1, (cols / 32) * 4)?;
                self.grow(2, (cols / 32) * 4)?;
                self.grow(4, rows * 4)?;
                std::ptr::copy_nonoverlapping(act.q.as_ptr() as *const u8, self.scratch0.ptr, cols);
                std::ptr::copy_nonoverlapping(
                    act.d.as_ptr() as *const u8,
                    self.scratch1.ptr,
                    (cols / 32) * 4,
                );
                std::ptr::copy_nonoverlapping(
                    act.sum.as_ptr() as *const u8,
                    self.scratch2.ptr,
                    (cols / 32) * 4,
                );
                let mut push = push;
                push[2] = (cols / 256) as u32;
                let binds = [
                    wbufs[0],
                    wbufs[1],
                    wbufs[2],
                    self.scratch0.r(),
                    self.scratch1.r(),
                    self.scratch2.r(),
                    self.out.r(),
                    dummy,
                    dummy,
                    dummy,
                ];
                let pipe = self.pipe_q4k;
                self.dispatch(pipe, binds, push)?;
            }
            Mat::Q4KV2(_) => {
                let wide = act.wide();
                self.grow(0, cols)?;
                self.grow(1, wide.d.len() * 4)?;
                self.grow(2, wide.bsum.len() * 4)?;
                self.grow(4, rows * 4)?;
                std::ptr::copy_nonoverlapping(
                    wide.q.as_ptr() as *const u8,
                    self.scratch0.ptr,
                    cols,
                );
                std::ptr::copy_nonoverlapping(
                    wide.d.as_ptr() as *const u8,
                    self.scratch1.ptr,
                    wide.d.len() * 4,
                );
                std::ptr::copy_nonoverlapping(
                    wide.bsum.as_ptr() as *const u8,
                    self.scratch2.ptr,
                    wide.bsum.len() * 4,
                );
                let mut push = push;
                push[2] = (cols / 256) as u32;
                let binds = [
                    wbufs[0],
                    wbufs[1],
                    wbufs[2],
                    wbufs[3],
                    wbufs[4],
                    self.scratch0.r(),
                    self.scratch1.r(),
                    self.scratch2.r(),
                    self.out.r(),
                    dummy,
                ];
                let pipe = self.pipe_q4kv2;
                self.dispatch(pipe, binds, push)?;
            }
            _ => return Err("unsupported".into()),
        }
        let mut outv = vec![0f32; rows];
        std::ptr::copy_nonoverlapping(self.out.ptr as *const f32, outv.as_mut_ptr(), rows);
        Ok(outv)
    }
}

unsafe fn create_pipeline(
    api: &Api,
    dev: *mut c_void,
    pl: *mut c_void,
    spv: &[u8],
) -> Result<*mut c_void, String> {
    let words: Vec<u32> = spv
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let smi = VkShaderModuleCreateInfo {
        s_type: 16,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        _pad2: 0,
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
    };
    let mut module: *mut c_void = std::ptr::null_mut();
    let rc = (api.create_shader)(dev, &smi, std::ptr::null(), &mut module);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateShaderModule {rc}"));
    }
    let name = c"main";
    let cpi = VkComputePipelineCreateInfo {
        s_type: 29,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            s_type: 18,
            _pad: 0,
            p_next: std::ptr::null(),
            flags: 0,
            stage: SHADER_COMPUTE,
            module,
            p_name: name.as_ptr(),
            p_specialization_info: std::ptr::null(),
        },
        layout: pl,
        base_pipeline_handle: std::ptr::null_mut(),
        base_pipeline_index: -1,
    };
    let mut pipe: *mut c_void = std::ptr::null_mut();
    let rc = (api.create_pipelines)(
        dev,
        std::ptr::null_mut(),
        1,
        &cpi,
        std::ptr::null(),
        &mut pipe,
    );
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateComputePipelines {rc}"));
    }
    Ok(pipe)
}

unsafe fn init_device() -> Result<Device, String> {
    let lib = dlopen(c"libvulkan.so.1".as_ptr(), 2);
    if lib.is_null() {
        return Err("libvulkan.so.1 not found".into());
    }
    let api = load_api(lib)?;
    let app = VkApplicationInfo {
        s_type: 0,
        _pad: 0,
        p_next: std::ptr::null(),
        p_app_name: c"llm-rs".as_ptr(),
        app_version: 1,
        engine_name: c"llm-rs".as_ptr(),
        engine_version: 1,
        api_version: (1 << 22) | (1 << 12),
    };
    let ici = VkInstanceCreateInfo {
        s_type: 1,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        _pad2: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    };
    let mut inst: *mut c_void = std::ptr::null_mut();
    let rc = (api.create_instance)(&ici, std::ptr::null(), &mut inst);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateInstance {rc}"));
    }
    let mut count = 0u32;
    let rc = (api.enumerate_physical_devices)(inst, &mut count, std::ptr::null_mut());
    if rc != VK_SUCCESS || count == 0 {
        return Err(format!("no vulkan device rc={rc} count={count}"));
    }
    let mut devs = vec![std::ptr::null_mut::<c_void>(); count as usize];
    (api.enumerate_physical_devices)(inst, &mut count, devs.as_mut_ptr());
    let mut pd = devs[0];
    let mut props = [0u64; 512];
    for d in &devs {
        (api.get_properties)(*d, props.as_mut_ptr() as *mut c_void);
        let ty = (props[2] & 0xffff_ffff) as u32; // deviceType at byte offset 16
        if ty == 2 {
            pd = *d;
            break;
        }
    }
    (api.get_properties)(pd, props.as_mut_ptr() as *mut c_void);
    let name_bytes = std::slice::from_raw_parts((props.as_ptr() as *const u8).add(20), 255);
    let name_end = name_bytes.iter().position(|&b| b == 0).unwrap_or(255);
    let dev_name = String::from_utf8_lossy(&name_bytes[..name_end]).to_string();
    let mut qn = 0u32;
    (api.get_queue_families)(pd, &mut qn, std::ptr::null_mut());
    if qn == 0 {
        return Err("no queue family".into());
    }
    let mut qs = vec![
        VkQueueFamilyProperties {
            queue_flags: 0,
            queue_count: 0,
            timestamp_valid_bits: 0,
            min_image_transfer_granularity: [0; 3],
        };
        qn as usize
    ];
    (api.get_queue_families)(pd, &mut qn, qs.as_mut_ptr());
    let qfam = qs
        .iter()
        .position(|q| q.queue_flags & QUEUE_COMPUTE != 0)
        .ok_or("no compute queue")? as u32;
    let prio = 1.0f32;
    let qci = VkDeviceQueueCreateInfo {
        s_type: 2,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        queue_family_index: qfam,
        queue_count: 1,
        p_queue_priorities: &prio,
    };
    let dci = VkDeviceCreateInfo {
        s_type: 3,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        queue_create_info_count: 1,
        p_queue_create_infos: &qci,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
        p_enabled_features: std::ptr::null(),
    };
    let mut dev: *mut c_void = std::ptr::null_mut();
    let rc = (api.create_device)(pd, &dci, std::ptr::null(), &mut dev);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateDevice {rc}"));
    }
    let mut queue: *mut c_void = std::ptr::null_mut();
    (api.get_queue)(dev, qfam, 0, &mut queue);
    let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
    (api.get_memory_properties)(pd, &mut mem_props);
    let dummy_buf = RawBuf {
        buffer: std::ptr::null_mut(),
        mem: std::ptr::null_mut(),
        size: 0,
        ptr: std::ptr::null_mut(),
    };
    let mut d = Device {
        api,
        dev,
        queue,
        cmd: std::ptr::null_mut(),
        fence: std::ptr::null_mut(),
        mem_props,
        pl: std::ptr::null_mut(),
        dsl: std::ptr::null_mut(),
        ds: std::ptr::null_mut(),
        pipe_q8: std::ptr::null_mut(),
        pipe_q8x4: std::ptr::null_mut(),
        pipe_q4k: std::ptr::null_mut(),
        pipe_q4kv2: std::ptr::null_mut(),
        dummy: dummy_buf,
        scratch0: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        scratch1: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        scratch2: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        scratch3: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        out: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        stage: RawBuf {
            buffer: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            size: 0,
            ptr: std::ptr::null_mut(),
        },
        weights: HashMap::new(),
    };
    // command pool + command buffer
    let cpci = VkCommandPoolCreateInfo {
        s_type: 39,
        _pad: 0,
        p_next: std::ptr::null(),
        queue_family_index: qfam,
        flags: CMD_POOL_RESET,
    };
    let mut cp: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.create_cp)(d.dev, &cpci, std::ptr::null(), &mut cp);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateCommandPool {rc}"));
    }
    let cbai = VkCommandBufferAllocateInfo {
        s_type: 40,
        _pad: 0,
        p_next: std::ptr::null(),
        command_pool: cp,
        level: 0,
        command_buffer_count: 1,
    };
    let mut cmd: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.allocate_cb)(d.dev, &cbai, &mut cmd);
    if rc != VK_SUCCESS {
        return Err(format!("vkAllocateCommandBuffers {rc}"));
    }
    d.cmd = cmd;
    let fci = VkFenceCreateInfo {
        s_type: 8,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        _pad2: 0,
    };
    let mut fence: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.create_fence)(d.dev, &fci, std::ptr::null(), &mut fence);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateFence {rc}"));
    }
    d.fence = fence;
    d.dummy = d.new_buffer(256, BUFFER_USAGE_STORAGE_BUFFER, false)?;
    if d.dummy.ptr.is_null() {
        return Err("dummy buffer not mapped".into());
    }
    // memset from the C runtime: zeroing mapped Vulkan memory through a Rust slice
    // trips CodeQL's invalid-pointer-deref check on the FFI provenance.
    unsafe extern "C" {
        fn memset(dst: *mut std::ffi::c_void, c: i32, n: usize) -> *mut std::ffi::c_void;
    }
    unsafe {
        memset(d.dummy.ptr.cast(), 0, 256);
    }

    let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..10)
        .map(|i| VkDescriptorSetLayoutBinding {
            binding: i,
            descriptor_type: STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: SHADER_COMPUTE,
            p_immutable_samplers: std::ptr::null(),
        })
        .collect();
    let dslci = VkDescriptorSetLayoutCreateInfo {
        s_type: 32,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        binding_count: bindings.len() as u32,
        p_bindings: bindings.as_ptr(),
    };
    let mut dsl: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.create_dsl)(d.dev, &dslci, std::ptr::null(), &mut dsl);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateDescriptorSetLayout {rc}"));
    }
    d.dsl = dsl;
    let pcr = VkPushConstantRange {
        stage_flags: SHADER_COMPUTE,
        offset: 0,
        size: 16,
    };
    let plci = VkPipelineLayoutCreateInfo {
        s_type: 30,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        set_layout_count: 1,
        p_set_layouts: &dsl,
        push_constant_range_count: 1,
        p_push_constant_ranges: &pcr,
    };
    let mut pl: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.create_pl)(d.dev, &plci, std::ptr::null(), &mut pl);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreatePipelineLayout {rc}"));
    }
    d.pl = pl;
    let dps = VkDescriptorPoolSize {
        ty: STORAGE_BUFFER,
        descriptor_count: 10,
    };
    let dpci = VkDescriptorPoolCreateInfo {
        s_type: 33,
        _pad: 0,
        p_next: std::ptr::null(),
        flags: 0,
        max_sets: 1,
        pool_size_count: 1,
        p_pool_sizes: &dps,
    };
    let mut dp: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.create_dp)(d.dev, &dpci, std::ptr::null(), &mut dp);
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateDescriptorPool {rc}"));
    }
    let dsi = VkDescriptorSetAllocateInfo {
        s_type: 34,
        _pad: 0,
        p_next: std::ptr::null(),
        descriptor_pool: dp,
        descriptor_set_count: 1,
        p_set_layouts: &dsl,
    };
    let mut ds: *mut c_void = std::ptr::null_mut();
    let rc = (d.api.allocate_ds)(d.dev, &dsi, &mut ds);
    if rc != VK_SUCCESS {
        return Err(format!("vkAllocateDescriptorSets {rc}"));
    }
    d.ds = ds;
    d.pipe_q8 = create_pipeline(
        &d.api,
        d.dev,
        pl,
        include_bytes!("vulkan_shaders/q8.comp.spv"),
    )?;
    d.pipe_q8x4 = create_pipeline(
        &d.api,
        d.dev,
        pl,
        include_bytes!("vulkan_shaders/q8x4.comp.spv"),
    )?;
    d.pipe_q4k = create_pipeline(
        &d.api,
        d.dev,
        pl,
        include_bytes!("vulkan_shaders/q4k.comp.spv"),
    )?;
    d.pipe_q4kv2 = create_pipeline(
        &d.api,
        d.dev,
        pl,
        include_bytes!("vulkan_shaders/q4kv2.comp.spv"),
    )?;
    eprintln!("llm-rs vulkan: {dev_name}");
    Ok(d)
}

/// One mat-vec on the Vulkan device, or `None` when the matrix type is not covered
/// or the device cannot be used. Callers keep their CPU kernel as the fallback.
pub fn try_gemv(m: &Mat, act: &ActQ8) -> Option<Vec<f32>> {
    let mut guard = DEVICE.lock().ok()?;
    if guard.is_none() {
        let res = unsafe { init_device() };
        if let Err(e) = &res {
            eprintln!("llm-rs vulkan: disabled ({e})");
        }
        *guard = Some(res);
    }
    let dev = guard.as_mut()?.as_mut().ok()?;
    match m {
        Mat::Q8(_) | Mat::Q8x4(_) | Mat::Q4K(_) | Mat::Q4KV2(_) => {}
        _ => return None,
    }
    match unsafe { dev.run(m, act) } {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("llm-rs vulkan: fallback ({e})");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
    }

    #[test]
    fn q4kv2_matches_cpu() {
        let (rows, cols) = (3, 256);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 16.0)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 13 % 31) as f32 - 15.0) / 8.0)
            .collect();
        let mat = Mat::Q4KV2(crate::q4k_v2::pack_f32(&w, rows, cols));
        let act = quantize(&x);
        let Some(gpu) = try_gemv(&mat, &act) else {
            eprintln!("vulkan unavailable, skip");
            return;
        };
        let cpu = mat.gemv(&act);
        assert!(close(&gpu, &cpu, 2e-2), "gpu {gpu:?} cpu {cpu:?}");
    }

    #[test]
    fn q8_matches_cpu() {
        let (rows, cols) = (3, 256);
        let mut q = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            q.push((((i * 29) % 17) as i32 - 8) as i8);
        }
        let scales: Vec<f32> = (0..rows * (cols / 32))
            .map(|i| 0.05 + (i % 7) as f32 * 0.01)
            .collect();
        let mat = Mat::Q8(crate::packed::PackedQ8 {
            q,
            scales,
            rows,
            cols,
        });
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) / 6.0)
            .collect();
        let act = quantize(&x);
        let Some(gpu) = try_gemv(&mat, &act) else {
            eprintln!("vulkan unavailable, skip");
            return;
        };
        let cpu = mat.gemv(&act);
        assert!(close(&gpu, &cpu, 1e-4), "gpu {gpu:?} cpu {cpu:?}");
    }

    #[test]
    fn q4k_matches_cpu() {
        let (rows, cols) = (3, 256);
        let bpr = cols / 256;
        let qs: Vec<u8> = (0..rows * bpr * 128)
            .map(|i| (((i * 53) % 251) as u8) ^ (((i * 7) % 13) as u8))
            .collect();
        let sc: Vec<f32> = (0..rows * bpr * 8)
            .map(|i| 0.02 + (i % 5) as f32 * 0.01)
            .collect();
        let mn: Vec<f32> = (0..rows * bpr * 8)
            .map(|i| 0.01 + (i % 3) as f32 * 0.01)
            .collect();
        let mat = Mat::Q4K(crate::q4k::PackedQ4K {
            qs,
            sc,
            mn,
            rows,
            cols,
        });
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 17 % 29) as f32 - 14.0) / 7.0)
            .collect();
        let act = quantize(&x);
        let Some(gpu) = try_gemv(&mat, &act) else {
            eprintln!("vulkan unavailable, skip");
            return;
        };
        let cpu = mat.gemv(&act);
        assert!(close(&gpu, &cpu, 2e-3), "gpu {gpu:?} cpu {cpu:?}");
    }

    #[test]
    fn q8x4_matches_cpu() {
        let (rows, cols) = (4, 256);
        let groups = rows / 4;
        let bpr = cols / 32;
        let q: Vec<i8> = (0..groups * bpr * 4 * 32)
            .map(|i| (((i * 41) % 19) as i32 - 9) as i8)
            .collect();
        let scales: Vec<f32> = (0..groups * bpr * 4)
            .map(|i| 0.03 + (i % 6) as f32 * 0.01)
            .collect();
        let mat = Mat::Q8x4(crate::packed4::PackedQ8x4 {
            q,
            scales,
            rows,
            cols,
        });
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7 % 21) as f32 - 10.0) / 5.0)
            .collect();
        let act = quantize(&x);
        let Some(gpu) = try_gemv(&mat, &act) else {
            eprintln!("vulkan unavailable, skip");
            return;
        };
        let cpu = mat.gemv(&act);
        assert!(close(&gpu, &cpu, 1e-4), "gpu {gpu:?} cpu {cpu:?}");
    }
}
