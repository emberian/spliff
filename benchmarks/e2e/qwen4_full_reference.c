// Independent CPU baseline using the same llama.cpp C API as unsloth_capture.c.
#include "llama.h"
#include <stdio.h>
#include <string.h>

static int run(struct llama_model *model, const char *prompt) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 6;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    llama_token ids[128];
    int n = llama_tokenize(vocab, prompt, strlen(prompt), ids, 126, false, false);
    if (n < 1) return 1;
    printf("%s", prompt);
    for (int i = 0; i < n; ++i) printf(" %d", ids[i]);
    puts("");
    for (int pos = 0; pos < n + 2; ++pos) {
        struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
        if (!batch || llama_batch_ext_add_token(batch, 0, ids[pos]) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &pos) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        llama_synchronize(ctx);
        llama_batch_ext_free(batch);
        if (pos + 1 < n) continue;
        const float *scores = llama_get_logits_ith(ctx, 0);
        if (!scores) return 1;
        int top[5] = {-1,-1,-1,-1,-1};
        for (int id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            for (int j = 0; j < 5; ++j) {
                if (top[j] >= 0 && scores[top[j]] >= scores[id]) continue;
                for (int k = 4; k > j; --k) top[k] = top[k-1];
                top[j] = id;
                break;
            }
        }
        for (int j = 0; j < 5; ++j)
            printf(" %d (%s) %.6f", top[j], llama_vocab_get_text(vocab,top[j]), scores[top[j]]);
        puts("");
        fflush(stdout);
        if (pos + 1 < n + 2) ids[pos+1] = top[0];
    }
    llama_free(ctx);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    for (int i = 2; i < argc; ++i) if (run(model, argv[i])) return 1;
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
