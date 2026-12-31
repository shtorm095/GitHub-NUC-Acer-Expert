#pragma once
#include "ggml.h"
#include <functional>
struct llama_model;
namespace ex5 {
void preload(const llama_model &) noexcept;
int tile();
bool tuning();
bool has_next();
void sample(int tokens,double elapsed);
struct Ahead {
    bool boundary; Ahead *previous; std::function<ggml_tensor*()> make;
    Ahead(bool more,std::function<ggml_tensor*()> fn,bool cross=false);

    ~Ahead();
};
ggml_tensor* stop(ggml_context*,ggml_tensor*,int);
ggml_tensor* start(ggml_context*,ggml_tensor*,int);
ggml_tensor* build(ggml_context*,ggml_tensor* x,ggml_tensor* ids,ggml_tensor* scores,
    ggml_tensor* gate,ggml_tensor* up,ggml_tensor* down,ggml_tensor* fused,int layer,bool rec,ggml_cgraph *graph=nullptr);
}
