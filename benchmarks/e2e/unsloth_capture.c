// Reference-only trace producer for llama.cpp 627e27c65c9c6aa9f737683cecba7d93dff4b99b.
// No llama.cpp dependency in the Rust GGUF reader, prover or verifier.
#include "llama.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int position;

static void save(const char *name, const void *data, size_t size) {
    char path[160];
    snprintf(path, sizeof(path), "%d-%s", position, name);
    FILE *out = fopen(path, "wb");
    if (!out || fwrite(data, 1, size, out) != size || fclose(out)) {
        perror(path);
        exit(1);
    }
}

static void activations(const struct ggml_tensor *t, const char *name, enum ggml_type type) {
    if (!ggml_is_contiguous(t) || t->type != GGML_TYPE_F32) {
        fprintf(stderr, "unsupported activation %s (%d)\n", t->name, t->type);
        exit(1);
    }
    size_t n = ggml_nelements(t);
    size_t bytes = ggml_row_size(type, n);
    void *buf = calloc(1, bytes);
    if (!buf) exit(1);
    ggml_get_type_traits_cpu(type)->from_float(t->data, buf, n);
    save(name, buf, bytes);
    free(buf);
}

static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    (void) unused;
    char name[64], out[96];
    int layer;
    if (sscanf(t->name, "%63[a-z_0-9]-%d", name, &layer) != 2 ||
        (strncmp(name, "ffn_", 4) && strncmp(name, "shared_expert_", 14))) return false;
    if (ask) return true;
    snprintf(out, sizeof(out), "%s-%d", name, layer);
    if (strcmp(out, t->name)) return true;
    if (!position && !layer)
        printf("%s type=%d n=%lld\n", name, t->type, (long long) ggml_nelements(t));
    if (!strcmp(name, "ffn_moe_logits")) {
        snprintf(out, sizeof(out), "ffn_input-%d", layer);
        save(out, t->src[1]->data, ggml_nbytes(t->src[1]));
        snprintf(out, sizeof(out), "xk-%d", layer);
        activations(t->src[1], out, GGML_TYPE_Q8_K);
        snprintf(out, sizeof(out), "x8-%d", layer);
        activations(t->src[1], out, GGML_TYPE_Q8_0);
    } else if (!strcmp(name, "ffn_moe_swiglu") || !strcmp(name, "ffn_swiglu")) {
        bool moe = !strcmp(name, "ffn_moe_swiglu");
        snprintf(out, sizeof(out), "down%s-%d", moe ? "k" : "8", layer);
        activations(t, out, moe ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0);
    }
    if (ggml_is_contiguous(t)) save(t->name, t->data, ggml_nbytes(t));
    return true;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 16;
    cp.cb_eval = capture;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    llama_token ids[128];
    int n = llama_tokenize(llama_model_get_vocab(model), argv[2], strlen(argv[2]), ids, 128, false, false);
    if (n < 1) return 1;
    save("tokens", ids, n * sizeof(*ids));
    for (position = 0; position < n; ++position) {
        printf("token %d = %d\n", position, ids[position]);
        struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
        if (!batch || llama_batch_ext_add_token(batch, 0, ids[position]) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &position) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        llama_synchronize(ctx);
        llama_batch_ext_free(batch);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
