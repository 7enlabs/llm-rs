//! Minimal CPU inference primitives.
//!
//! Deliberate scope: no dependencies, no allocator in the hot path, and every
//! kernel has a scalar reference used by tests.
//!
//! Layers:
//! - [`gguf`]: read GGUF headers, metadata and tensor bytes (range reads allowed)
//! - [`dequant`]: Q4_0, Q8_0, Q4_K, Q6_K dequantization, ported from ggml
//! - [`quant`]: f32 to int8 activation quantization, one scale per 32 values
//! - [`gemv`]: int8 matrix-vector product, AVX2 with a scalar fallback

pub mod agent;
pub mod agent_grpo;
pub mod agent_rl;
#[cfg(all(feature = "ascend", unix))]
pub mod ascend;
pub mod audio;
pub mod backend;
pub mod bpe;
pub mod config;
pub mod context;
pub mod dequant;
pub mod dpo;
pub mod drafter;
pub mod ds2;
pub mod embedding;
pub mod eval_suite;
pub mod expert_cache;
pub mod formats;
pub mod fp8;
#[cfg(target_arch = "x86_64")]
pub mod gemm_i8;
pub mod gemv;
pub mod gguf;
pub mod gguf_write;
pub mod grpo;
pub mod hf_config;
pub mod hf_load;
pub mod hf_model;
pub mod iq2s;
pub mod iq3s;
pub mod json;
pub mod kv4;
pub mod kv_pool;
pub mod lfm3;
pub mod lfm3_chat;
pub mod lfm3_image;
pub mod lfm3_vl;
pub mod lora;
pub mod mamba;
pub mod media;
pub mod mmap;
pub mod model;
pub mod mxfp4;
pub mod nemotron;
pub mod nvfp4;
pub mod opd;
pub mod pack;
pub mod packed;
pub mod packed4;
pub mod png;
pub mod pool;
pub mod prompt_cache;
pub mod q4k;
pub mod q4k_v2;
pub mod q5k;
pub mod q6k;
pub mod q6k_v2;
pub mod quality;
pub mod quant;
mod quant_q4k;
pub mod redteam;
pub mod robot;
pub mod safetensors;
pub mod safetensors_shards;
pub mod scheduler;
pub mod shard;
pub mod slots;
pub mod spec_policy;
pub mod spectrum;
pub mod speculative;
pub mod stage;
pub mod state;
pub mod tensor_map;
pub mod tokenizer;
pub mod tokenizer_vn;
pub mod tool;
pub mod train;
pub mod verify;
pub mod video;
#[cfg(unix)]
pub mod vulkan;

/// Optional CUDA/cuBLAS Q8 decode path, selected by the `cuda` feature.
#[cfg(all(feature = "cuda", unix))]
pub mod cuda;

#[cfg(not(unix))]
pub mod vulkan {
    pub fn try_gemv(_m: &crate::model::Mat, _act: &crate::quant::ActQ8) -> Option<Vec<f32>> {
        None
    }
}
pub mod wav;

pub use gguf::Gguf;
