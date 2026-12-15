//! LFM3 chat prompt assembly for the vision path.
//!
//! The HF processor renders `chat_template.jinja` and then swaps each
//! `<|image|>` marker for the image tokens the processor counted. A single user
//! turn is all the eval needs, so the renderer is written out in Rust rather
//! than reimplementing Jinja.
//!
//! Layout, with `<think></think>` because thinking is off:
//! `<|startoftext|><|im_start|>user\n<|vision_start|><|image|>...<|vision_end|>TEXT<|im_end|>\n<|im_start|>assistant\n<think></think>`

use crate::tokenizer::Tokenizer;

fn special(tok: &Tokenizer, name: &str) -> Result<u32, String> {
    tok.token_to_id
        .get(name)
        .copied()
        .ok_or_else(|| format!("vocabulary has no {name} token"))
}

/// Token ids for one user turn, expanding the image marker to `image_tokens`.
pub fn user_turn(tok: &Tokenizer, text: &str, image_tokens: usize) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    ids.push(special(tok, "<|startoftext|>")?);
    ids.push(special(tok, "<|im_start|>")?);
    ids.extend(tok.encode("user\n"));
    if image_tokens > 0 {
        ids.push(special(tok, "<|vision_start|>")?);
        let marker = special(tok, "<|image|>")?;
        ids.extend(std::iter::repeat_n(marker, image_tokens));
        ids.push(special(tok, "<|vision_end|>")?);
    }
    ids.extend(tok.encode(text));
    ids.push(special(tok, "<|im_end|>")?);
    ids.extend(tok.encode("\n"));
    ids.push(special(tok, "<|im_start|>")?);
    ids.extend(tok.encode("assistant\n"));
    ids.push(special(tok, "<think>")?);
    ids.push(special(tok, "</think>")?);
    Ok(ids)
}

/// Token ids for a text-only turn, same frame without the vision markers.
pub fn user_turn_text(tok: &Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    user_turn(tok, text, 0)
}
