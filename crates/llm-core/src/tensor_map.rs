//! Mapping between the tensor names a gguf ships and the names HuggingFace transformers uses.
//!
//! Generated from `gguf-py/gguf/constants.py` and `gguf-py/gguf/tensor_mapping.py`, master, 07/12/2026,
//! then corrected against the safetensors headers of real checkpoints (see the notes on each family).
//! Every HuggingFace name here is one llama.cpp carries for the same tensor. First name is the canonical
//! spelling, verified present in a real checkpoint where that was possible.
//!
//! Three things a loader has to know and this table records:
//!
//! - Expert tensors: gguf stacks all experts into one tensor (`ffn_gate_exps`, indexed by `{e}` rows),
//!   transformers ships one module per expert (`.experts.{j}.`).
//! - Fused tensors: Phi-3 ships `qkv_proj` and `gate_up_proj` where Llama ships three and two separate
//!   matrices, so the same architecture needs a split step, not just a rename.
//! - Tied heads: Qwen2.5-0.5B has no `lm_head.weight` at all; the head is the embedding table.
//!
//! Do not hand-edit. Regenerate, then re-verify against the checkpoint headers.

/// One architecture's tensor map: gguf name (`{i}` block index, `{j}` expert index) to the HuggingFace
/// names that may carry the same tensor, best first.
pub struct TensorMap {
    /// The value of `general.architecture` in the gguf metadata.
    pub arch: &'static str,
    pub entries: &'static [(&'static str, &'static [&'static str])],
}

impl TensorMap {
    /// The HuggingFace names for one gguf tensor, best first.
    pub fn hf_names(&self, gguf: &str) -> Option<&'static [&'static str]> {
        self.entries
            .iter()
            .find(|(g, _)| *g == gguf)
            .map(|(_, h)| *h)
    }

    /// Whether this family stacks its experts into one tensor, as `ffn_gate_exps` does.
    pub fn stacks_experts(&self) -> bool {
        self.hf_names("blk.{i}.ffn_gate_exps").is_some()
    }

    /// Whether attention arrives as one fused `qkv` matrix instead of three.
    ///
    /// Phi-3 is the family here that does; a loader that assumes the split form silently misses the
    /// attention weights and would attend with zeros.
    pub fn fuses_qkv(&self) -> bool {
        self.hf_names("blk.{i}.attn_qkv").is_some() && self.hf_names("blk.{i}.attn_q").is_none()
    }

    /// Whether the feed-forward gate and up arrive fused into one matrix.
    pub fn fuses_gate_up(&self) -> bool {
        self.hf_names("blk.{i}.ffn_gate_up").is_some()
    }

    /// Every gguf tensor this architecture may contain.
    pub fn gguf_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.entries.iter().map(|(g, _)| *g)
    }
}

/// `gemma2`. 14 tensors. Gated repo, its header could not be read, so this row comes from llama.cpp alone.
#[rustfmt::skip]
pub static GEMMA2: TensorMap = TensorMap {
    arch: "gemma2",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.k_proj.weight", "model.layers.{i}.self_attn.k_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.wk.weight", "model.transformer.blocks.{i}.k_proj.weight"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.q_proj.weight", "model.layers.{i}.self_attn.q_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.wq.weight", "model.transformer.blocks.{i}.q_proj.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value.weight", "model.layers.{i}.attention.query_key_value.weight", "model.layers.{i}.self_attn.qkv_proj.weight", "model.layers.layers.{i}.mixer.qkv_proj.weight", "model.layers.{i}.self_attn.language_expert_query_key_value.weight", "model.layers.{i}.linear_attn.in_proj_qkv.weight"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.v_proj.weight", "model.layers.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.wv.weight", "model.transformer.blocks.{i}.v_proj.weight", "model.blocks.{i}.attn.attn_value.weight"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj.weight", "model.lilicorr.layers.{i}.mlp.down_proj.weight", "model.lilicorr.feature_mlp.{i}.down_proj.weight", "model.layers.{i}.mlp.dense_4h_to_h.weight", "model.layers.{i}.mlp.fc2.weight", "model.layers.layers.{i}.mlp.down_proj.weight"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj.weight", "model.layers.layers.{i}.mlp.gate_proj.weight", "model.layers.{i}.feed_forward.w1.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.pre_feedforward_layernorm.weight", "model.layers.{i}.pre_ff_layernorm.weight", "model.layers.{i}.pre_mlp_layernorm.weight", "model.layers.{i}.pre_feedforward_norm.weight"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj.weight", "model.lilicorr.layers.{i}.mlp.up_proj.weight", "model.lilicorr.feature_mlp.{i}.up_proj.weight", "model.layers.{i}.mlp.dense_h_to_4h.weight", "model.layers.{i}.mlp.fc1.weight", "model.layers.{i}.mlp.gate_up_proj.weight"]),
        ("blk.{i}.post_attention_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.layers.{i}.post_self_attn_layernorm.weight", "model.layers.{i}.post_attn_norm.weight", "model.layers.layers.{i}.post_mixer_norm.weight", "model.layers.{i}.post_operator_norm.weight", "model.layers.{i}.post_attention_norm.weight"]),
        ("blk.{i}.post_ffw_norm", &["model.layers.{i}.post_feedforward_layernorm.weight", "model.layers.{i}.post_mlp_layernorm.weight", "model.layers.{i}.post_ffn_norm.weight", "model.layers.layers.{i}.post_mlp_norm.weight", "model.layers.{i}.mlp.combine_output_norm.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// `llama`. 19 tensors. Verified against NousResearch/Llama-2-7b-hf (2 shards, 323 tensors): the first name
/// below is present there.
#[rustfmt::skip]
pub static LLAMA: TensorMap = TensorMap {
    arch: "llama",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.k_proj.weight", "model.layers.{i}.self_attn.k_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.wk.weight", "model.transformer.blocks.{i}.k_proj.weight"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.q_proj.weight", "model.layers.{i}.self_attn.q_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.wq.weight", "model.transformer.blocks.{i}.q_proj.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value.weight", "model.layers.{i}.attention.query_key_value.weight", "model.layers.{i}.self_attn.qkv_proj.weight", "model.layers.layers.{i}.mixer.qkv_proj.weight", "model.layers.{i}.self_attn.language_expert_query_key_value.weight", "model.layers.{i}.linear_attn.in_proj_qkv.weight"]),
        ("blk.{i}.attn_rot_embd", &[]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.v_proj.weight", "model.layers.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.wv.weight", "model.transformer.blocks.{i}.v_proj.weight", "model.blocks.{i}.attn.attn_value.weight"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj.weight", "model.lilicorr.layers.{i}.mlp.down_proj.weight", "model.lilicorr.feature_mlp.{i}.down_proj.weight", "model.layers.{i}.mlp.dense_4h_to_h.weight", "model.layers.{i}.mlp.fc2.weight", "model.layers.layers.{i}.mlp.down_proj.weight"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj.weight", "model.layers.layers.{i}.mlp.gate_proj.weight", "model.layers.{i}.feed_forward.w1.weight"]),
        ("blk.{i}.ffn_gate_inp", &["model.layers.{i}.block_sparse_moe.gate.weight", "model.layers.{i}.mlp.gate.weight", "model.layers.{i}.block_sparse_moe.router.layer.weight", "model.layers.{i}.block_sparse_moe.router.weight", "model.layers.{i}.feed_forward.router.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.lilicorr.layers.{i}.mlp_norm.weight", "model.lilicorr.feature_mlp.{i}.norm.weight", "model.layers.{i}.ln2.weight", "model.layers.{i}.ffn_norm.weight", "model.layers.{i}.pre_moe_norm.weight"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj.weight", "model.lilicorr.layers.{i}.mlp.up_proj.weight", "model.lilicorr.feature_mlp.{i}.up_proj.weight", "model.layers.{i}.mlp.dense_h_to_4h.weight", "model.layers.{i}.mlp.fc1.weight", "model.layers.{i}.mlp.gate_up_proj.weight"]),
        ("output", &["lm_head.weight", "lm_head.linear.weight", "model.lm_head.weight", "model.transformer.ff_out.weight", "model.unembed.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// `phi3`. 12 tensors. Verified against microsoft/Phi-3-mini-4k-instruct: it ships `qkv_proj` and `gate_up_proj`
/// fused, and has no separate q, k, v or up.
#[rustfmt::skip]
pub static PHI3: TensorMap = TensorMap {
    arch: "phi3",
    entries: &[
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.qkv_proj.weight"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj.weight", "model.lilicorr.layers.{i}.mlp.down_proj.weight", "model.lilicorr.feature_mlp.{i}.down_proj.weight", "model.layers.{i}.mlp.dense_4h_to_h.weight", "model.layers.{i}.mlp.fc2.weight", "model.layers.layers.{i}.mlp.down_proj.weight"]),
        ("blk.{i}.ffn_gate_up", &["model.layers.{i}.mlp.gate_up_proj.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.lilicorr.layers.{i}.mlp_norm.weight", "model.lilicorr.feature_mlp.{i}.norm.weight", "model.layers.{i}.ln2.weight", "model.layers.{i}.ffn_norm.weight", "model.layers.{i}.pre_moe_norm.weight"]),
        ("output", &["lm_head.weight", "lm_head.linear.weight", "model.lm_head.weight", "model.transformer.ff_out.weight", "model.unembed.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// `qwen2`. 13 tensors. Verified against Qwen/Qwen2.5-0.5B (290 tensors). That checkpoint has no `lm_head`; the
/// head is tied to the embedding table, so `hf_names("output")` is a hint, not a guarantee.
#[rustfmt::skip]
pub static QWEN2: TensorMap = TensorMap {
    arch: "qwen2",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.k_proj.weight", "model.layers.{i}.self_attn.k_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.wk.weight", "model.transformer.blocks.{i}.k_proj.weight"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.q_proj.weight", "model.layers.{i}.self_attn.q_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.wq.weight", "model.transformer.blocks.{i}.q_proj.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value.weight", "model.layers.{i}.attention.query_key_value.weight", "model.layers.{i}.self_attn.qkv_proj.weight", "model.layers.layers.{i}.mixer.qkv_proj.weight", "model.layers.{i}.self_attn.language_expert_query_key_value.weight", "model.layers.{i}.linear_attn.in_proj_qkv.weight"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.v_proj.weight", "model.layers.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.wv.weight", "model.transformer.blocks.{i}.v_proj.weight", "model.blocks.{i}.attn.attn_value.weight"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj.weight", "model.lilicorr.layers.{i}.mlp.down_proj.weight", "model.lilicorr.feature_mlp.{i}.down_proj.weight", "model.layers.{i}.mlp.dense_4h_to_h.weight", "model.layers.{i}.mlp.fc2.weight", "model.layers.layers.{i}.mlp.down_proj.weight"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj.weight", "model.layers.layers.{i}.mlp.gate_proj.weight", "model.layers.{i}.feed_forward.w1.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.lilicorr.layers.{i}.mlp_norm.weight", "model.lilicorr.feature_mlp.{i}.norm.weight", "model.layers.{i}.ln2.weight", "model.layers.{i}.ffn_norm.weight", "model.layers.{i}.pre_moe_norm.weight"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj.weight", "model.lilicorr.layers.{i}.mlp.up_proj.weight", "model.lilicorr.feature_mlp.{i}.up_proj.weight", "model.layers.{i}.mlp.dense_h_to_4h.weight", "model.layers.{i}.mlp.fc1.weight", "model.layers.{i}.mlp.gate_up_proj.weight"]),
        ("output", &["lm_head.weight", "lm_head.linear.weight", "model.lm_head.weight", "model.transformer.ff_out.weight", "model.unembed.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// `qwen2moe`. 16 tensors. Verified against Qwen/Qwen1.5-MoE-A2.7B (8 shards, 4659 tensors): its router is
/// `mlp.gate`, each expert is its own module, and there is no dense feed-forward.
#[rustfmt::skip]
pub static QWEN2MOE: TensorMap = TensorMap {
    arch: "qwen2moe",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.k_proj.weight", "model.layers.{i}.self_attn.k_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.wk.weight", "model.transformer.blocks.{i}.k_proj.weight"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.q_proj.weight", "model.layers.{i}.self_attn.q_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.wq.weight", "model.transformer.blocks.{i}.q_proj.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value.weight", "model.layers.{i}.attention.query_key_value.weight", "model.layers.{i}.self_attn.qkv_proj.weight", "model.layers.layers.{i}.mixer.qkv_proj.weight", "model.layers.{i}.self_attn.language_expert_query_key_value.weight", "model.layers.{i}.linear_attn.in_proj_qkv.weight"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.v_proj.weight", "model.layers.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.wv.weight", "model.transformer.blocks.{i}.v_proj.weight", "model.blocks.{i}.attn.attn_value.weight"]),
        ("blk.{i}.ffn_down_exps", &["model.layers.{i}.mlp.experts.{j}.down_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w2.weight"]),
        ("blk.{i}.ffn_down_shexp", &["model.layers.{i}.share_expert.down_proj.weight"]),
        ("blk.{i}.ffn_gate_exps", &["model.layers.{i}.mlp.experts.{j}.gate_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w1.weight"]),
        ("blk.{i}.ffn_gate_inp", &["model.layers.{i}.mlp.gate.weight", "model.layers.{i}.block_sparse_moe.gate.weight", "model.layers.{i}.block_sparse_moe.router.layer.weight", "model.layers.{i}.block_sparse_moe.router.weight", "model.layers.{i}.feed_forward.router.weight"]),
        ("blk.{i}.ffn_gate_shexp", &["model.layers.{i}.share_expert.gate_proj.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.lilicorr.layers.{i}.mlp_norm.weight", "model.lilicorr.feature_mlp.{i}.norm.weight", "model.layers.{i}.ln2.weight", "model.layers.{i}.ffn_norm.weight", "model.layers.{i}.pre_moe_norm.weight"]),
        ("blk.{i}.ffn_up_exps", &["model.layers.{i}.mlp.experts.{j}.up_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w3.weight"]),
        ("blk.{i}.ffn_up_shexp", &["model.layers.{i}.feed_forward.down_proj.weight", "model.layers.{i}.share_expert.up_proj.weight"]),
        ("output", &["lm_head.weight", "lm_head.linear.weight", "model.lm_head.weight", "model.transformer.ff_out.weight", "model.unembed.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// `qwen3`. 15 tensors. Adds `q_norm` and `k_norm`, which is what Qwen3 changed from Qwen2.
#[rustfmt::skip]
pub static QWEN3: TensorMap = TensorMap {
    arch: "qwen3",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.k_proj.weight", "model.layers.{i}.self_attn.k_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.k_proj.weight", "model.layers.{i}.attention.wk.weight", "model.transformer.blocks.{i}.k_proj.weight"]),
        ("blk.{i}.attn_k_norm", &["model.layers.{i}.self_attn.k_norm.weight", "model.layers.{i}.self_attn.k_layernorm.weight", "model.layers.{i}.self_attn.key_layernorm.weight", "model.layers.{i}.attention.key_layernorm.weight", "model.layers.layers.{i}.mixer.k.weight"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm.weight", "model.lilicorr.layers.{i}.attn_norm.weight", "model.layers.{i}.ln1.weight", "model.layers.layers.{i}.norm.weight", "model.layers.layers.{i}.pre_mixer_norm.weight", "model.layers.{i}.attention_norm.weight"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj.weight", "model.lilicorr.layers.{i}.attn.out_proj.weight", "model.layers.{i}.attention.o_proj.weight", "model.layers.{i}.attention.dense.weight", "model.layers.{i}.self_attn.out_proj.weight", "model.layers.{i}.self_attn.linear_attn.weight"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.q_proj.weight", "model.layers.{i}.self_attn.q_proj_no_perm.weight", "model.layers.layers.{i}.self_attn.q_proj.weight", "model.layers.{i}.attention.wq.weight", "model.transformer.blocks.{i}.q_proj.weight"]),
        ("blk.{i}.attn_q_norm", &["model.layers.{i}.self_attn.q_norm.weight", "model.layers.{i}.self_attn.q_layernorm.weight", "model.layers.{i}.self_attn.query_layernorm.weight", "model.layers.{i}.attention.query_layernorm.weight", "model.layers.layers.{i}.mixer.q.weight"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value.weight", "model.layers.{i}.attention.query_key_value.weight", "model.layers.{i}.self_attn.qkv_proj.weight", "model.layers.layers.{i}.mixer.qkv_proj.weight", "model.layers.{i}.self_attn.language_expert_query_key_value.weight", "model.layers.{i}.linear_attn.in_proj_qkv.weight"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.v_proj.weight", "model.layers.layers.{i}.self_attn.v_proj.weight", "model.layers.{i}.attention.wv.weight", "model.transformer.blocks.{i}.v_proj.weight", "model.blocks.{i}.attn.attn_value.weight"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj.weight", "model.lilicorr.layers.{i}.mlp.down_proj.weight", "model.lilicorr.feature_mlp.{i}.down_proj.weight", "model.layers.{i}.mlp.dense_4h_to_h.weight", "model.layers.{i}.mlp.fc2.weight", "model.layers.layers.{i}.mlp.down_proj.weight"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj.weight", "model.layers.layers.{i}.mlp.gate_proj.weight", "model.layers.{i}.feed_forward.w1.weight"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm.weight", "model.lilicorr.layers.{i}.mlp_norm.weight", "model.lilicorr.feature_mlp.{i}.norm.weight", "model.layers.{i}.ln2.weight", "model.layers.{i}.ffn_norm.weight", "model.layers.{i}.pre_moe_norm.weight"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj.weight", "model.lilicorr.layers.{i}.mlp.up_proj.weight", "model.lilicorr.feature_mlp.{i}.up_proj.weight", "model.layers.{i}.mlp.dense_h_to_4h.weight", "model.layers.{i}.mlp.fc1.weight", "model.layers.{i}.mlp.gate_up_proj.weight"]),
        ("output", &["lm_head.weight", "lm_head.linear.weight", "model.lm_head.weight", "model.transformer.ff_out.weight", "model.unembed.weight"]),
        ("output_norm", &["model.norm.weight", "model.final_layernorm.weight", "lm_head.ln.weight", "model.norm_f.weight", "model.ln_out.weight"]),
        ("token_embd", &["model.embed_tokens.weight", "model.tok_embeddings.weight", "model.embedding.weight", "model.embeddings.weight", "model.word_embeddings.weight"]),
    ],
};

/// Every map in this file.
pub static ALL: &[&TensorMap] = &[&GEMMA2, &LLAMA, &PHI3, &QWEN2, &QWEN2MOE, &QWEN3];

/// Look one architecture up by `general.architecture`.
pub fn by_arch(arch: &str) -> Option<&'static TensorMap> {
    if let Some(m) = ALL.iter().copied().find(|m| m.arch == arch) {
        return Some(m);
    }
    // Families whose HuggingFace tensors are named exactly as llama's. Mistral is the one that matters here:
    // it is a different `model_type`, its `rope_theta` is often absent from config.json (meaning 10000), and
    // its checkpoints carry the same `model.layers.N.self_attn.q_proj` names. Copying the 19 row table under
    // a second name would be a second place for the same bug.
    match arch {
        "mistral" => Some(&LLAMA),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Core tensors every decoder-only family needs, with the split and fused spellings. A family must
    /// answer for one form of each: attention, feed-forward, embedding, output.
    #[test]
    fn every_family_answers_for_attention_and_feed_forward() {
        for m in ALL {
            let attn = ["blk.{i}.attn_q", "blk.{i}.attn_qkv"];
            let ffn = if m.stacks_experts() {
                vec![
                    "blk.{i}.ffn_gate_exps",
                    "blk.{i}.ffn_up_exps",
                    "blk.{i}.ffn_down_exps",
                ]
            } else if m.fuses_gate_up() {
                vec!["blk.{i}.ffn_gate_up", "blk.{i}.ffn_down"]
            } else {
                vec!["blk.{i}.ffn_gate", "blk.{i}.ffn_up", "blk.{i}.ffn_down"]
            };
            assert!(
                attn.iter().any(|g| m.hf_names(g).is_some()),
                "{}: neither split nor fused attention",
                m.arch
            );
            for g in ffn {
                assert!(m.hf_names(g).is_some(), "{}: no mapping for {g}", m.arch);
            }
            for g in [
                "token_embd",
                "output_norm",
                "blk.{i}.attn_norm",
                "blk.{i}.attn_output",
                "blk.{i}.ffn_norm",
            ] {
                assert!(m.hf_names(g).is_some(), "{}: no mapping for {g}", m.arch);
            }
        }
    }

    /// The first name must be the spelling actually present in a checkpoint, for the families whose
    /// headers were read. This is the assertion that would have caught `block_sparse_moe.gate` being
    /// listed ahead of `mlp.gate` for Qwen1.5-MoE, and `shared` being used for `token_embd`.
    #[test]
    fn the_canonical_name_is_one_a_real_checkpoint_ships() {
        let cases: [(&TensorMap, &str, &str); 9] = [
            (&LLAMA, "token_embd", "model.embed_tokens.weight"),
            (
                &LLAMA,
                "blk.{i}.attn_q",
                "model.layers.{i}.self_attn.q_proj.weight",
            ),
            (
                &LLAMA,
                "blk.{i}.attn_output",
                "model.layers.{i}.self_attn.o_proj.weight",
            ),
            (
                &LLAMA,
                "blk.{i}.ffn_down",
                "model.layers.{i}.mlp.down_proj.weight",
            ),
            (
                &QWEN2,
                "blk.{i}.ffn_gate",
                "model.layers.{i}.mlp.gate_proj.weight",
            ),
            (
                &QWEN2MOE,
                "blk.{i}.ffn_gate_inp",
                "model.layers.{i}.mlp.gate.weight",
            ),
            (
                &QWEN2MOE,
                "blk.{i}.ffn_gate_exps",
                "model.layers.{i}.mlp.experts.{j}.gate_proj.weight",
            ),
            (
                &PHI3,
                "blk.{i}.attn_qkv",
                "model.layers.{i}.self_attn.qkv_proj.weight",
            ),
            (
                &PHI3,
                "blk.{i}.ffn_gate_up",
                "model.layers.{i}.mlp.gate_up_proj.weight",
            ),
        ];
        for (m, gguf, want) in cases {
            assert_eq!(m.hf_names(gguf).unwrap()[0], want, "{} {gguf}", m.arch);
        }
    }

    /// The two shape questions a loader has to ask before it tries a rename.
    #[test]
    fn fused_and_stacked_flags_describe_the_family() {
        assert!(PHI3.fuses_qkv(), "Phi-3 ships qkv fused");
        assert!(PHI3.fuses_gate_up(), "Phi-3 ships gate and up fused");
        assert!(!LLAMA.fuses_qkv());
        assert!(!LLAMA.fuses_gate_up());
        assert!(QWEN2MOE.stacks_experts());
        assert!(!LLAMA.stacks_experts());
    }

    /// The lookup key is `general.architecture`, the lowercase gguf string, not the enum name.
    #[test]
    fn by_arch_uses_the_gguf_spelling() {
        for want in ["llama", "qwen2", "qwen3", "gemma2", "phi3", "qwen2moe"] {
            assert_eq!(by_arch(want).map(|m| m.arch), Some(want), "lookup {want}");
        }
        assert!(
            by_arch("LLAMA").is_none(),
            "uppercase enum names are not what a gguf carries"
        );
        assert!(by_arch("not-a-real-arch").is_none());
        for m in ALL {
            assert!(by_arch(m.arch).is_some(), "{} unreachable", m.arch);
        }
    }

    /// Two entries for the same gguf key would make the second silently unreachable.
    #[test]
    fn no_duplicate_gguf_names() {
        for m in ALL {
            let mut seen = std::collections::BTreeSet::new();
            for (g, _) in m.entries {
                assert!(seen.insert(*g), "{}: {g} appears twice", m.arch);
            }
        }
    }

    /// Every name has to be usable as a template with the documented placeholders only.
    #[test]
    fn every_name_uses_the_documented_placeholders() {
        for m in ALL {
            for (g, names) in m.entries {
                for s in std::iter::once(*g).chain(names.iter().copied()) {
                    assert!(!s.contains("{bid}"), "{}: {s} still uses {{bid}}", m.arch);
                    let opens = s.matches('{').count();
                    let known = s.matches("{i}").count() + s.matches("{j}").count();
                    assert_eq!(
                        opens, known,
                        "{}: {s} has an undocumented placeholder",
                        m.arch
                    );
                }
            }
        }
    }

    /// Expert rows and expert modules must agree about the expert index.
    #[test]
    fn expert_tensors_all_carry_the_expert_index() {
        for m in ALL {
            for g in [
                "blk.{i}.ffn_gate_exps",
                "blk.{i}.ffn_up_exps",
                "blk.{i}.ffn_down_exps",
            ] {
                if let Some(names) = m.hf_names(g) {
                    for n in names {
                        assert!(
                            n.contains("{j}"),
                            "{}: {g} -> {n} has no expert index",
                            m.arch
                        );
                    }
                }
            }
        }
    }
}
