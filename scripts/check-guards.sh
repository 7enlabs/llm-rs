#!/usr/bin/env bash
# Every bug in the 09/12 note has a test. This script proves each test can actually fail: it puts the bug back,
# runs the one test that is supposed to catch it, and reports the guard as blind if the test stays green.
#
#   scripts/check-guards.sh          # all cases
#   scripts/check-guards.sh rope     # only cases whose name contains "rope"
#
# A green test next to a live bug is the failure mode this catches. Two guards in this repo were exactly that:
# `forward_layers_agrees_with_forward_under_qk_norm` compared two paths that could both be wrong, and the
# `llm-ppl` test pinned `masked_loss` while the shift lived at a call site no test could see.
#
# It copies each file before editing it and puts the copy back on exit, even on a dirty tree, so a run leaves the
# working tree as it found it. A compile error counts as "not caught": the test never ran, and a broken build is
# not evidence about the test.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
filter=${1:-}
tmp=$(mktemp -d)
touched=()
trap 'for f in "${touched[@]:-}"; do [ -f "$tmp/$(basename "$f")" ] && cp "$tmp/$(basename "$f")" "$f"; done; rm -rf "$tmp"' EXIT

# mutate <file> <old> <new> [nth]: replace the nth exact occurrence, and stop if the text is not there.
# A guard whose bug no longer applies to the code is worth knowing about, so a missing anchor is an error, not a
# skip.
mutate() {
    python3 - "$1" "$2" "$3" "${4:-1}" <<'PY'
import sys, pathlib
path, old, new, nth = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
p = pathlib.Path(path)
s = p.read_text()
seen, at = 0, -1
while seen < nth:
    at = s.find(old, at + 1)
    if at < 0:
        raise SystemExit(f"mutate: occurrence {nth} of {old.splitlines()[0][:50]!r} not found in {path}")
    seen += 1
p.write_text(s[:at] + new + s[at + len(old):])
PY
}

pass=0
blind=()
broken=()

# gate <name> <file> <old> <new> <nth> <cargo test args...>
gate() {
    local name=$1 file=$2 old=$3 new=$4 nth=$5
    shift 5
    if [ -n "$filter" ] && [[ "$name" != *"$filter"* ]]; then
        return
    fi
    touched+=("$file")
    cp "$file" "$tmp/$(basename "$file")"
    local log="$tmp/$name.log"
    if ! mutate "$file" "$old" "$new" "$nth" 2>"$log"; then
        printf 'ANCHOR %s\n' "$name"
        sed 's/^/       /' "$log"
        broken+=("$name")
        cp "$tmp/$(basename "$file")" "$file"
        return
    fi
    cargo test "$@" >"$log" 2>&1
    local rc=$?
    cp "$tmp/$(basename "$file")" "$file"
    if [ $rc -eq 0 ]; then
        printf 'BLIND  %s: the bug is back and the test still passes\n' "$name"
        grep -E '^test result|running [0-9]+ test' "$log" | sed 's/^/       /'
        blind+=("$name")
    elif grep -qE 'running 0 tests|test result: ok\. 0 passed' "$log"; then
        printf 'NOTEST %s: no test matched the filter, so nothing was checked\n' "$name"
        broken+=("$name")
    elif grep -qE 'test result: FAILED|panicked at|^error: test failed' "$log"; then
        printf 'CAUGHT %s\n' "$name"
        grep -E 'panicked at|test result: FAILED' "$log" | head -2 | sed 's/^/       /'
        pass=$((pass + 1))
    else
        printf 'BROKEN %s: the run failed without a failing test\n' "$name"
        grep -E '^error(\[|:)' "$log" | head -3 | sed 's/^/       /'
        broken+=("$name")
    fi
}

# 1. The loader took the head width from `d / n_head` instead of `attention.key_length`.
gate loader_head_dim crates/llm-core/src/train/from_gguf.rs \
    'let hd = u_or(&g, &p("attention.key_length"), d / n_head).max(1);' \
    'let hd = (d / n_head).max(1);' 1 \
    -p llm-bench --test parity_engine_train

# 2. The training block dropped the QK norm it was given.
gate train_qk_norm crates/llm-core/src/train/attn.rs \
    'finish(&mut qh, self.n_head, qd, self.q_norm.as_ref());' \
    'finish(&mut qh, self.n_head, qd, None);' 1 \
    -p llm-core --lib a_qk_norm_that_is_present_moves_the_answer

# 3. The training block rotated with one rope layout whatever the architecture asked for.
gate train_rope_layout crates/llm-core/src/train/attn.rs \
    'rope_head(head, pos, self.rope_base, self.rope_interleaved);' \
    'rope_head(head, pos, self.rope_base, true);' 1 \
    -p llm-core --lib rope_head_and_the_engine_rotate_the_same_pairs

# 4. The attention buffers were sized at `d` instead of `q_dim`, which is only equal on square heads.
gate buffer_width crates/llm-core/src/train/attn.rs \
    'let qd = self.q_dim();' \
    'let qd = self.d;' 1 \
    -p llm-bench --test parity_engine_train

# 5. The engine ignored the QK norm a file carries.
gate engine_qk_norm crates/llm-core/src/model.rs \
    '                if let Some(n) = &layer.q_norm {
                    rmsnorm_into(head, n, c.eps, &mut head_buf);
                    head.copy_from_slice(&head_buf);
                }
' '' 1 \
    -p llm-core --lib a_qk_norm_in_the_engine_moves_the_logits

# 6. Saving wrote `attn_output.weight` as [d, q_dim] when gguf dims are [cols, rows].
gate writer_attn_output crates/llm-core/src/train/from_gguf.rs \
    'vec![qw as u64, d as u64],' \
    'vec![d as u64, qw as u64],' 1 \
    -p llm-bench --test parity_engine_train a_saved_checkpoint

# 7. llm-ppl scored every position against itself instead of the next token.
gate ppl_shift crates/llm-bench/src/bin/llm-ppl.rs \
    '(ids[..ids.len() - 1].to_vec(), ids[1..].to_vec())' \
    '(ids.to_vec(), ids.to_vec())' 1 \
    -p llm-bench --bin llm-ppl

# 8. The writer wrote bool with tag 4, which is UINT32 and four bytes wide, and pushed one byte.
gate gguf_bool_tag crates/llm-core/src/gguf_write.rs \
    'out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*b));' \
    'out.extend_from_slice(&4u32.to_le_bytes());
            out.push(u8::from(*b));' 1 \
    -p llm-core --lib bool_tag

# 9. The layered path allocated `head_buf` empty while the flat path allocated head_dim values.
gate layered_head_buf crates/llm-core/src/model.rs \
    'let mut head_buf = vec![0f32; c.head_dim];' \
    'let mut head_buf = Vec::new();' 2 \
    -p llm-core --lib forward_layers_agrees

# 10. The HuggingFace path rotated at the plain angles while the config said `linear`.
gate hf_rope_linear crates/llm-core/src/hf_model.rs \
    'rope_pos_scale = 1.0 / f;' \
    'rope_pos_scale = 1.0;' 1 \
    -p llm-core --lib a_linear_scale_moves_the_logits_to_half_the_position

# 11. The loader applied a factor to a scaling kind it cannot apply instead of refusing it.
gate hf_rope_refusal crates/llm-core/src/hf_model.rs \
    'Some(s) if s.kind == "linear" => {' \
    'Some(s) if true => {' 1 \
    -p llm-core --lib an_unapplied_rope_scale_is_refused_by_name

# 12. `linear` was read and thrown away: the rule returns the factor instead of the position it divides by.
gate gguf_rope_rule crates/llm-core/src/model.rs \
    'Ok(GgufRope { pos_scale: 1.0 / factor as f32, yarn: None })' \
    'Ok(GgufRope { pos_scale: 1.0, yarn: None })' 1 \
    -p llm-core --lib a_gguf_linear_scale_divides_the_position

# 13. The gguf loader kept the field at 1.0, so the block in the file reached nothing.
gate gguf_rope_loader crates/llm-core/src/model.rs \
    'let rope = rope_scaling_for(&g.kv, &arch)?;' \
    'let rope = GgufRope { pos_scale: 1.0, yarn: None };' 1 \
    -p llm-core --lib a_gguf_linear_scale_reaches_the_angles

# 14. The rotation truncated the fractional position a linear factor produces, which is the same as no factor.
gate gguf_rope_forward crates/llm-core/src/model.rs \
    'let theta = pos / base.powf((2 * i) as f32 / dim as f32);' \
    'let theta = pos.trunc() / base.powf((2 * i) as f32 / dim as f32);' 1 \
    -p llm-core --lib a_half_position_rotates_to_between_its_neighbours

# 15. Yarn on a gguf lost its original context length, so the reference frequency blend was wrong.
gate gguf_yarn_loader crates/llm-core/src/model.rs \
    'orig_ctx: orig as f32,' \
    'orig_ctx: 0.0,' 1 \
    -p llm-core --lib a_gguf_yarn_scale_builds_the_reference_table

# 16. The HuggingFace loader stopped applying llama3 scaling to the forward pass.
gate hf_llama3_loader crates/llm-core/src/hf_model.rs \
    'Some(s) if s.kind == "llama3" => {' \
    'Some(s) if s.kind == "llama3-disabled" => {' 1 \
    -p llm-core --lib a_llama3_scale_matches_the_reference_wavelength_blend

# 17. The gguf loader left residual scaling at 1.0, so the declared flag did nothing.
gate gguf_resid_loader crates/llm-core/src/model.rs \
    '1.0 / (cfg.n_layer as f32).sqrt()' \
    '1.0' 1 \
    -p llm-bench --test parity_engine_train residual_scaling_is_applied_the_same_way_by_both_loaders

# 18. The batched prefill path dropped residual scaling while the single-token path kept it.
gate prefill_resid_scale crates/llm-core/src/model.rs \
    'x[b][i] += rs * aos[b][i];' \
    'x[b][i] += aos[b][i];' 1 \
    -p llm-bench --test parity_engine_train residual_scaling_is_applied_the_same_way_by_both_loaders

# 19. The HuggingFace forward kept carrying the field but stopped multiplying the attention branch.
gate hf_resid_forward crates/llm-core/src/hf_model.rs \
    'let rs = m.resid_scale;' \
    'let rs = 1.0;' 1 \
    -p llm-core --lib residual_scale_changes_the_huggingface_forward

# 20. The off-support mean read zero whatever the trainer thought of the sampled token.
gate offsupport_mean crates/llm-core/src/train/off_support.rs \
    'let mean = diffs.iter().sum::<f32>() / n as f32;' \
    'let mean = 0.0f32;' 1 \
    -p llm-core --lib a_trainer_that_lost_a_token_shows_up_in_every_number

# 21. The scorer read a negation as the answer it negates, so `not paris` scored as right.
gate checker_negation crates/llm-core/src/quality.rs \
    'if left_ok && right_ok && !negated_at(&a, start, end) {' \
    'if left_ok && right_ok {' 1 \
    -p llm-core --lib the_checker_agrees_with_every_decoy

echo
if [ ${#blind[@]} -gt 0 ] || [ ${#broken[@]} -gt 0 ]; then
    printf 'guards that need work: %s\n' "${blind[*]:-}${broken[*]:+ }${broken[*]:-}" >&2
    exit 1
fi
printf '%d guards, every one of them went red with its bug back.\n' "$pass"
