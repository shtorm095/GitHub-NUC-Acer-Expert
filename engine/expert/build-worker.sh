#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
dest=$(realpath -m "${1:-out}")
mkdir -p "$dest"
q=ggml/src/ggml-cpu/arch/x86
{
sed -n '1,300p;515,553p' $q/quants.c
echo '#undef GGML_CPU_FP16_TO_FP32
#define GGML_CPU_FP16_TO_FP32(x) _cvtsh_ss(x)'
sed -n '2167,2750p' $q/quants.c
sed -n '630,/^}/p;2883,/^}/p' ggml/src/ggml-quants.c
sed -n '1278,1325p' ggml/src/ggml-cpu/vec.h
echo 'void ggml_vec_swiglu_f32(int n,float *y,const float *x,const float *g){
    for(int i=0;i<n;i+=8)_mm256_storeu_ps(y+i,_mm256_mul_ps(ggml_v_silu(_mm256_loadu_ps(x+i)),_mm256_loadu_ps(g+i)));
}'
} >"$dest/kernels.c" 
# Preserve the rounding of the generic ggml-base Q8_K quantizer on FMA-capable CPUs.
sed -i 's/int v = nearest_int(iscale\*x\[j\]);/volatile float scaled = iscale*x[j]; int v = nearest_int(scaled);/' "$dest/kernels.c"
flags=(-mavx2 -mfma -mf16c -O3 -DNDEBUG -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -I$q)
cc "${flags[@]}" -c "$dest/kernels.c" -o "$dest/kernels.o"
zig cc -target x86_64-windows-gnu "${flags[@]}" -c "$dest/kernels.c" -o "$dest/kernels.obj"
cc -O2 -Ivendor/hash -c vendor/hash/sha256/sha256.c -o "$dest/sha.o"
g++ -std=c++17 "${flags[@]}" expert/worker.cpp ggml/src/ggml-cpu/tiled/tiled-kernel.cpp "$dest/kernels.o" "$dest/sha.o" -pthread -ldl -o "$dest/worker"
zig c++ -std=c++17 -target x86_64-windows-gnu "${flags[@]}" expert/worker.cpp ggml/src/ggml-cpu/tiled/tiled-kernel.cpp "$dest/kernels.obj" -lws2_32 -lbcrypt -s -o "$dest/Acer09.exe"
