//! Mapping between the tensor names a gguf ships and the names HuggingFace transformers uses.
//!
//! Generated from `gguf-py/gguf/constants.py` and `gguf-py/gguf/tensor_mapping.py`, master, 07/12/2026.
//! Every HuggingFace name here is one of the names that file carries for the same tensor, so a family
//! `convert_hf_to_gguf.py` handles round-trips through this map. First name is the canonical spelling.
//!
//! Expert tensors differ in shape as well as name: gguf stacks all experts into one tensor indexed by
//! `{e}` rows, transformers ships one module per expert. The `{j}` in those entries is the expert index.
//!
//! Do not hand-edit. Regenerate from the two files named above.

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

    /// Every gguf tensor this architecture may contain.
    pub fn gguf_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.entries.iter().map(|(g, _)| *g)
    }
}

/// `gemma2`. 14 tensors.
#[rustfmt::skip]
pub static GEMMA2: TensorMap = TensorMap {
    arch: "gemma2",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj", "model.lilicorr.layers.{i}.mlp.down_proj", "model.lilicorr.feature_mlp.{i}.down_proj", "model.layers.{i}.mlp.dense_4h_to_h", "model.layers.{i}.mlp.fc2", "model.layers.layers.{i}.mlp.down_proj"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj", "model.layers.layers.{i}.mlp.gate_proj", "model.layers.{i}.feed_forward.w1"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.pre_feedforward_layernorm", "model.layers.{i}.pre_ff_layernorm.weight", "model.layers.{i}.pre_mlp_layernorm", "model.layers.{i}.pre_feedforward_norm"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj", "model.lilicorr.layers.{i}.mlp.up_proj", "model.lilicorr.feature_mlp.{i}.up_proj", "model.layers.{i}.mlp.dense_h_to_4h", "model.layers.{i}.mlp.fc1", "model.layers.{i}.mlp.gate_up_proj"]),
        ("blk.{i}.post_attention_norm", &["model.layers.{i}.post_attention_layernorm", "model.layers.{i}.post_self_attn_layernorm", "model.layers.{i}.post_attn_norm", "model.layers.layers.{i}.post_mixer_norm.weight", "model.layers.{i}.post_operator_norm", "model.layers.{i}.post_attention_norm"]),
        ("blk.{i}.post_ffw_norm", &["model.layers.{i}.post_feedforward_layernorm", "model.layers.{i}.post_mlp_layernorm", "model.layers.{i}.post_ffn_norm", "model.layers.layers.{i}.post_mlp_norm.weight", "model.layers.{i}.mlp.combine_output_norm"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// `llama`. 15 tensors.
#[rustfmt::skip]
pub static LLAMA: TensorMap = TensorMap {
    arch: "llama",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_rot_embd", &["model.layers.{i}.self_attn.rotary_emb.inv_freq", "model.layers.layers.{i}.self_attn.rotary_emb.inv_freq"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj", "model.lilicorr.layers.{i}.mlp.down_proj", "model.lilicorr.feature_mlp.{i}.down_proj", "model.layers.{i}.mlp.dense_4h_to_h", "model.layers.{i}.mlp.fc2", "model.layers.layers.{i}.mlp.down_proj"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj", "model.layers.layers.{i}.mlp.gate_proj", "model.layers.{i}.feed_forward.w1"]),
        ("blk.{i}.ffn_gate_inp", &["model.layers.{i}.block_sparse_moe.gate.weight", "model.layers.{i}.block_sparse_moe.gate", "model.layers.{i}.mlp.gate", "model.layers.{i}.block_sparse_moe.router.layer", "model.layers.{i}.block_sparse_moe.router", "model.layers.{i}.feed_forward.router"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm", "model.lilicorr.layers.{i}.mlp_norm", "model.lilicorr.feature_mlp.{i}.norm", "model.layers.{i}.ln2", "model.layers.{i}.ffn_norm", "model.layers.{i}.pre_moe_norm"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj", "model.lilicorr.layers.{i}.mlp.up_proj", "model.lilicorr.feature_mlp.{i}.up_proj", "model.layers.{i}.mlp.dense_h_to_4h", "model.layers.{i}.mlp.fc1", "model.layers.{i}.mlp.gate_up_proj"]),
        ("output", &["lm_head.weight", "lm_head", "lm_head.linear", "model.lm_head", "model.transformer.ff_out", "model.unembed"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// `phi3`. 12 tensors.
#[rustfmt::skip]
pub static PHI3: TensorMap = TensorMap {
    arch: "phi3",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj", "model.lilicorr.layers.{i}.mlp.down_proj", "model.lilicorr.feature_mlp.{i}.down_proj", "model.layers.{i}.mlp.dense_4h_to_h", "model.layers.{i}.mlp.fc2", "model.layers.layers.{i}.mlp.down_proj"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm", "model.lilicorr.layers.{i}.mlp_norm", "model.lilicorr.feature_mlp.{i}.norm", "model.layers.{i}.ln2", "model.layers.{i}.ffn_norm", "model.layers.{i}.pre_moe_norm"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj", "model.lilicorr.layers.{i}.mlp.up_proj", "model.lilicorr.feature_mlp.{i}.up_proj", "model.layers.{i}.mlp.dense_h_to_4h", "model.layers.{i}.mlp.fc1", "model.layers.{i}.mlp.gate_up_proj"]),
        ("output", &["lm_head.weight", "lm_head", "lm_head.linear", "model.lm_head", "model.transformer.ff_out", "model.unembed"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// `qwen2`. 13 tensors.
#[rustfmt::skip]
pub static QWEN2: TensorMap = TensorMap {
    arch: "qwen2",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj", "model.lilicorr.layers.{i}.mlp.down_proj", "model.lilicorr.feature_mlp.{i}.down_proj", "model.layers.{i}.mlp.dense_4h_to_h", "model.layers.{i}.mlp.fc2", "model.layers.layers.{i}.mlp.down_proj"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj", "model.layers.layers.{i}.mlp.gate_proj", "model.layers.{i}.feed_forward.w1"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm", "model.lilicorr.layers.{i}.mlp_norm", "model.lilicorr.feature_mlp.{i}.norm", "model.layers.{i}.ln2", "model.layers.{i}.ffn_norm", "model.layers.{i}.pre_moe_norm"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj", "model.lilicorr.layers.{i}.mlp.up_proj", "model.lilicorr.feature_mlp.{i}.up_proj", "model.layers.{i}.mlp.dense_h_to_4h", "model.layers.{i}.mlp.fc1", "model.layers.{i}.mlp.gate_up_proj"]),
        ("output", &["lm_head.weight", "lm_head", "lm_head.linear", "model.lm_head", "model.transformer.ff_out", "model.unembed"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// `qwen2moe`. 17 tensors.
#[rustfmt::skip]
pub static QWEN2MOE: TensorMap = TensorMap {
    arch: "qwen2moe",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down_exps", &["model.layers.{i}.mlp.experts.{j}.down_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w2.weight"]),
        ("blk.{i}.ffn_down_shexp", &["model.layers.{i}.share_expert.down_proj"]),
        ("blk.{i}.ffn_gate_exps", &["model.layers.{i}.mlp.experts.{j}.gate_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w1.weight"]),
        ("blk.{i}.ffn_gate_inp", &["model.layers.{i}.block_sparse_moe.gate.weight", "model.layers.{i}.block_sparse_moe.gate", "model.layers.{i}.mlp.gate", "model.layers.{i}.block_sparse_moe.router.layer", "model.layers.{i}.block_sparse_moe.router", "model.layers.{i}.feed_forward.router"]),
        ("blk.{i}.ffn_gate_shexp", &["model.layers.{i}.share_expert.gate_proj"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm", "model.lilicorr.layers.{i}.mlp_norm", "model.lilicorr.feature_mlp.{i}.norm", "model.layers.{i}.ln2", "model.layers.{i}.ffn_norm", "model.layers.{i}.pre_moe_norm"]),
        ("blk.{i}.ffn_up_exps", &["model.layers.{i}.mlp.experts.{j}.up_proj.weight", "model.layers.{i}.block_sparse_moe.experts.{j}.w3.weight"]),
        ("blk.{i}.ffn_up_shexp", &["model.layers.{i}.feed_forward.down_proj", "model.layers.{i}.share_expert.up_proj"]),
        ("output", &["lm_head.weight", "lm_head", "lm_head.linear", "model.lm_head", "model.transformer.ff_out", "model.unembed"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// `qwen3`. 15 tensors.
#[rustfmt::skip]
pub static QWEN3: TensorMap = TensorMap {
    arch: "qwen3",
    entries: &[
        ("blk.{i}.attn_k", &["model.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.k_proj", "model.layers.{i}.self_attn.k_proj_no_perm", "model.layers.layers.{i}.self_attn.k_proj", "model.layers.{i}.attention.wk", "model.transformer.blocks.{i}.k_proj"]),
        ("blk.{i}.attn_k_norm", &["model.layers.{i}.self_attn.k_norm.weight", "model.layers.{i}.self_attn.k_layernorm", "model.layers.{i}.self_attn.key_layernorm", "model.layers.{i}.attention.key_layernorm", "model.layers.{i}.self_attn.k_norm", "model.layers.layers.{i}.mixer.k"]),
        ("blk.{i}.attn_norm", &["model.layers.{i}.input_layernorm", "model.lilicorr.layers.{i}.attn_norm", "model.layers.{i}.ln1", "model.layers.layers.{i}.norm", "model.layers.layers.{i}.pre_mixer_norm", "model.layers.{i}.attention_norm"]),
        ("blk.{i}.attn_output", &["model.layers.{i}.self_attn.o_proj", "model.lilicorr.layers.{i}.attn.out_proj", "model.layers.{i}.attention.o_proj", "model.layers.{i}.attention.dense", "model.layers.{i}.self_attn.out_proj", "model.layers.{i}.self_attn.linear_attn"]),
        ("blk.{i}.attn_q", &["model.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.q_proj", "model.layers.{i}.self_attn.q_proj_no_perm", "model.layers.layers.{i}.self_attn.q_proj", "model.layers.{i}.attention.wq", "model.transformer.blocks.{i}.q_proj"]),
        ("blk.{i}.attn_q_norm", &["model.layers.{i}.self_attn.q_norm.weight", "model.layers.{i}.self_attn.q_layernorm", "model.layers.{i}.self_attn.query_layernorm", "model.layers.{i}.attention.query_layernorm", "model.layers.{i}.self_attn.q_norm", "model.layers.layers.{i}.mixer.q"]),
        ("blk.{i}.attn_qkv", &["model.layers.{i}.self_attn.query_key_value", "model.layers.{i}.attention.query_key_value", "model.layers.{i}.self_attn.qkv_proj", "model.layers.layers.{i}.mixer.qkv_proj", "model.layers.{i}.self_attn.language_expert_query_key_value", "model.layers.{i}.linear_attn.in_proj_qkv"]),
        ("blk.{i}.attn_v", &["model.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.v_proj", "model.layers.layers.{i}.self_attn.v_proj", "model.layers.{i}.attention.wv", "model.transformer.blocks.{i}.v_proj", "model.blocks.{i}.attn.attn_value"]),
        ("blk.{i}.ffn_down", &["model.layers.{i}.mlp.down_proj", "model.lilicorr.layers.{i}.mlp.down_proj", "model.lilicorr.feature_mlp.{i}.down_proj", "model.layers.{i}.mlp.dense_4h_to_h", "model.layers.{i}.mlp.fc2", "model.layers.layers.{i}.mlp.down_proj"]),
        ("blk.{i}.ffn_gate", &["model.layers.{i}.mlp.gate_proj", "model.layers.layers.{i}.mlp.gate_proj", "model.layers.{i}.feed_forward.w1"]),
        ("blk.{i}.ffn_norm", &["model.layers.{i}.post_attention_layernorm", "model.lilicorr.layers.{i}.mlp_norm", "model.lilicorr.feature_mlp.{i}.norm", "model.layers.{i}.ln2", "model.layers.{i}.ffn_norm", "model.layers.{i}.pre_moe_norm"]),
        ("blk.{i}.ffn_up", &["model.layers.{i}.mlp.up_proj", "model.lilicorr.layers.{i}.mlp.up_proj", "model.lilicorr.feature_mlp.{i}.up_proj", "model.layers.{i}.mlp.dense_h_to_4h", "model.layers.{i}.mlp.fc1", "model.layers.{i}.mlp.gate_up_proj"]),
        ("output", &["lm_head.weight", "lm_head", "lm_head.linear", "model.lm_head", "model.transformer.ff_out", "model.unembed"]),
        ("output_norm", &["model.norm.weight", "model.norm", "model.final_layernorm", "lm_head.ln", "model.norm_f", "model.ln_out"]),
        ("token_embd", &["model.embed_tokens.weight", "model.embed_tokens", "model.tok_embeddings", "model.embedding", "model.embeddings", "model.word_embeddings"]),
    ],
};

/// Every map in this file.
pub static ALL: &[&TensorMap] = &[&GEMMA2, &LLAMA, &PHI3, &QWEN2, &QWEN2MOE, &QWEN3];

/// Look one architecture up by `general.architecture`.
pub fn by_arch(arch: &str) -> Option<&'static TensorMap> {
    ALL.iter().copied().find(|m| m.arch == arch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each family must answer for the tensors every decoder-only model needs; a missing one means the
    /// checkpoint cannot be loaded at all.
    #[test]
    fn every_family_maps_the_core_tensors() {
        let core = [
            "token_embd",
            "output_norm",
            "blk.{i}.attn_norm",
            "blk.{i}.attn_q",
            "blk.{i}.attn_k",
            "blk.{i}.attn_v",
            "blk.{i}.attn_output",
            "blk.{i}.ffn_norm",
        ];
        let dense_ffn = ["blk.{i}.ffn_up", "blk.{i}.ffn_down"];
        let moe_ffn = [
            "blk.{i}.ffn_gate_exps",
            "blk.{i}.ffn_up_exps",
            "blk.{i}.ffn_down_exps",
        ];
        for m in ALL {
            let ffn: &[&str] = if m.stacks_experts() {
                &moe_ffn
            } else {
                &dense_ffn
            };
            for want in core.iter().chain(ffn.iter()) {
                let names = m
                    .hf_names(want)
                    .unwrap_or_else(|| panic!("{}: no mapping for {want}", m.arch));
                assert!(!names.is_empty(), "{}: {want} maps to nothing", m.arch);
                for n in names {
                    assert!(
                        n.starts_with("model.") || n.starts_with("lm_head"),
                        "{}: {want} maps to {n}, which is not a transformers name for this family",
                        m.arch
                    );
                }
            }
        }
    }

    /// A loader tries the list in order, so the first name must be the spelling transformers ships.
    #[test]
    fn the_canonical_name_comes_first() {
        let cases: [(&TensorMap, &str, &str); 7] = [
            (
                &LLAMA,
                "blk.{i}.attn_q",
                "model.layers.{i}.self_attn.q_proj",
            ),
            (&LLAMA, "blk.{i}.ffn_gate", "model.layers.{i}.mlp.gate_proj"),
            (&LLAMA, "blk.{i}.ffn_down", "model.layers.{i}.mlp.down_proj"),
            (
                &LLAMA,
                "blk.{i}.attn_output",
                "model.layers.{i}.self_attn.o_proj",
            ),
            (&LLAMA, "token_embd", "model.embed_tokens.weight"),
            (
                &QWEN3,
                "blk.{i}.attn_q_norm",
                "model.layers.{i}.self_attn.q_norm.weight",
            ),
            (
                &QWEN2MOE,
                "blk.{i}.ffn_gate_exps",
                "model.layers.{i}.mlp.experts.{j}.gate_proj.weight",
            ),
        ];
        for (m, gguf, want) in cases {
            assert_eq!(m.hf_names(gguf).unwrap()[0], want, "{} {gguf}", m.arch);
        }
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

    /// Every name has to be usable as a template: no stray `{bid}`, and only the placeholders this map
    /// documents.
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

    /// Expert rows and expert modules must agree about the expert index, or a conversion would silently
    /// write the gate matrix where the up matrix belongs.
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
