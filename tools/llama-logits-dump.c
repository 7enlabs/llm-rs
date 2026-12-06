// Dump llama.cpp's logits for a prompt, in the layout `LLM_RS_DUMP_LOGITS` writes.
//
// usage: llama-logits-dump <model.gguf> <prompt> <n_steps> <out.bin> [threads]
//
// Writes n_steps * n_vocab little endian f32, one block of n_vocab per decoding step, no header,
// greedy decoding (argmax), so `llm-logits-diff` can compare it against llm-rs token by token.
// The token ids it picks are printed to stdout, which is what makes a mismatch readable.
//
// Built against the tree in /data/workspace/llama.cpp (llama.h, libllama.so).

#include "llama.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t argmax(const float *v, int32_t n) {
    uint32_t best = 0;
    for (int32_t i = 1; i < n; i++) {
        if (v[i] > v[best]) {
            best = (uint32_t) i;
        }
    }
    return best;
}

// A batch that carries the logits of the last token only: the prefill needs no more, and a decode
// step is one token.
static struct llama_batch batch_tokens(llama_token *tokens, int32_t n, int32_t pos0) {
    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; i++) {
        b.token[i]      = tokens[i];
        b.pos[i]        = pos0 + i;
        b.n_seq_id[i]   = 1;
        b.seq_id[i][0]  = 0;
        b.logits[i]     = (i == n - 1) ? 1 : 0;
    }
    b.n_tokens = n;
    return b;
}

static void fail(const char *what) {
    fprintf(stderr, "llama-logits-dump: %s\n", what);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <prompt> <n_steps> <out.bin> [threads]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *prompt     = argv[2];
    const int   n_steps    = atoi(argv[3]);
    const char *out_path   = argv[4];
    const int   n_threads  = argc > 5 ? atoi(argv[5]) : 4;

    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) fail("cannot load the model");

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_token *toks = malloc(sizeof(llama_token) * (strlen(prompt) + 8));
    int32_t n_tok = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), toks,
                                   (int32_t) strlen(prompt) + 8, true, false);
    if (n_tok < 0) fail("tokenize failed (buffer too small)");
    if (n_tok == 0) fail("prompt tokenized to nothing");

    printf("prompt tokens:");
    for (int32_t i = 0; i < n_tok; i++) printf(" %d", toks[i]);
    printf("\n");

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = (uint32_t) (n_tok + n_steps + 8);
    cp.n_batch   = (uint32_t) (n_tok + n_steps + 8);
    cp.n_threads = n_threads;
    cp.no_perf   = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("cannot create the context");

    FILE *out = fopen(out_path, "wb");
    if (!out) fail("cannot open the output file");

    struct llama_batch b = batch_tokens(toks, n_tok, 0);
    if (llama_decode(ctx, b) != 0) fail("prefill decode failed");
    llama_batch_free(b);

    int written = 0;
    for (int step = 0; step < n_steps; step++) {
        const float *logits = llama_get_logits(ctx);
        if (!logits) fail("no logits after decode");
        if (fwrite(logits, sizeof(float), (size_t) n_vocab, out) != (size_t) n_vocab) {
            fail("short write");
        }
        written++;
        const uint32_t next = argmax(logits, n_vocab);
        printf("step %d: %u\n", step, next);
        if (next == (uint32_t) llama_vocab_eos(vocab)) {
            break;
        }
        llama_token one = (llama_token) next;
        b = batch_tokens(&one, 1, n_tok + step);
        if (llama_decode(ctx, b) != 0) fail("decode failed");
        llama_batch_free(b);
    }

    fclose(out);
    printf("%d steps, vocab %d, %ld bytes\n", written, n_vocab,
           (long) written * n_vocab * (long) sizeof(float));
    fflush(stdout);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(toks);
    return 0;
}
