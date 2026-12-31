# Expert 0.9.4

Linux x86-64, GNU 14.2, llama.cpp b13368. Windows x64 helper cross-compiled with Zig. GPU runs used Mesa llvmpipe over local TCP with synthetic tensors. No physical Windows, USB4, Iris Xe, Radeon, full-size GGUF or production Docker test. Timings are local observations only.

The shader uses packed vector reads, route grouping and workgroup tiles of 256 hidden values. A single submission includes two dispatches separated by a compute memory barrier. A fence gates CPU access to the result. The host still combines routes. The mapped cache holds the active layer and is invalidated on a layer or model change. This is not zero-copy.

On the first batch for each layer, the reference path uses parallel CPU tiles to check every weighted contribution and token sum. The previous build checked separate intermediate projections. The graph test independently compares against ggml. Validation timing alone cannot predict application speed. The 2048 × 512 graph was close to the absolute error threshold of 0.0001. Validate target hardware before relying on GPU mode.

## Loopback, reconnection, shader variants, installation simulation and artifact checksums

```
version: 1.2.0-dev (build 13368, commit 7b923e60-expert094)
built with GNU 14.2.0 for Linux x86_64
PASS background staging and ACK before first prompt 0
pass 0 sent 3244032 reused 0
PASS background staging and ACK before first prompt 1
pass 1 sent 0 reused 3244032
PASS 12 completions, matching tokens and top-6, no weight payload on second connection
mid-request disconnect fallback passed
Inference completed before LOAD ACK. Bytes 1622016 tokens [10, 10, 10, 10]
Unacknowledged bank discarded, local result verified
EX9 layer=0 type=delta tokens=64 tasks=256 limit=4 pack_us=43 net_us=0 acer_us=0 local_us=2031 next_attention_hc_us=992 prejoin_us=1420 boundary=0 overlap_us=0 compute_min_us=0 wait_us=0 poll_validate_us=179 rescue_us=3529 merge_us=32 mode=fallback
Deferred join fallback OK, tokens [10, 10, 10, 10] max logprob error 0.0
Completion returned while worker stopped. Late 1 busy 7
Worker pause and recovery OK, tokens [10, 10, 10, 10] max logprob error 0.0
EX9 graph tests passed
joined 703 late 9 busy 6
RPCs 616 compute overlap estimated positive 599 across layers 165
boundaries 172 positive overlap 172
HTTP OK
PASS subgroup=1 cold 110592, warm 0, replacement 110592, warm 0, output ratio 2.0
PASS subgroup=0 cold 110592, warm 0, replacement 110592, warm 0, output ratio 2.0
tokens=256 d=256 h=256 fused=1 max_abs=3.72529e-09 reference_peak=0.0168954
tokens=128 d=2048 h=512 fused=0 max_abs=8.90195e-05 reference_peak=0.226995
EX9 graph tests passed
version: 1.2.0-dev (build 13368, commit 7b923e60-expert094)
built with GNU 14.2.0 for Linux x86_64
PASS PowerShell syntax (tree-sitter only)
PASS PowerShell syntax (tree-sitter only)
PASS PowerShell syntax (tree-sitter only)
Mode restoration OK in simulation
nuc_media.py success+restore OK
a07899128769f83e0a64eef894ea6ee2a94c4953c65a321975db1397e041d57a  NUC/llama-server
386db2eedbda1da2decccfd87c3fc4659cabf5bcd3652caa55391e52194805bb  NUC/expert-test
6c6017528525b6e63a5ddaca273b9028798f1fa084693c9355699e527e763bcd  NUC/run.sh
733daa420fd4c30479e177c1b9dd70ac8dd03faa1468645fb6d195b0c9a850f6  Acer/Acer09.exe
6ea6fb9499aeaf2a455d9c78f75f1f8e1f55d795ec8b6171165501eb2d1c0f99  Tests/worker
Tests/gpu-host.log
EX9 Vulkan subgroup=1 fused=1
EX9 Vulkan layer=6 copied_bytes=26050560 slots=12
EX9 Vulkan layer=6 fused_error=5.84093e-05 gpu_us=465494 cpu_parallel_us=49073 checked=524288 selected=1
EX9 Vulkan layer=6 copied_bytes=0 slots=12
EX9 Vulkan layer=6 copied_bytes=0 slots=12
tokens=32 d=256 h=256 fused=0 max_abs=2.32831e-09 reference_peak=0.0159581
tokens=64 d=256 h=256 fused=0 max_abs=2.79397e-09 reference_peak=0.0162999
tokens=128 d=256 h=256 fused=1 max_abs=2.79397e-09 reference_peak=0.0168954
tokens=259 d=256 h=256 fused=0 max_abs=4.25708e-06 reference_peak=0.016741
tokens=256 d=256 h=256 fused=1 max_abs=3.72529e-09 reference_peak=0.0168954
tokens=128 d=2048 h=512 fused=0 max_abs=8.90195e-05 reference_peak=0.226995
Tests/gpu-peer.log
EX9 Vulkan subgroup=1 fused=1
EX9 Vulkan layer=6 copied_bytes=26050560 slots=12
EX9 Vulkan layer=6 fused_error=2.09517e-08 gpu_us=558048 cpu_parallel_us=24580 checked=524288 selected=1
EX9 Vulkan layer=6 copied_bytes=0 slots=12
Tests/portable94/gpu-host.log
EX9 Vulkan subgroup=0 fused=1
EX9 Vulkan layer=6 copied_bytes=26050560 slots=12
EX9 Vulkan layer=6 fused_error=5.84093e-05 gpu_us=728672 cpu_parallel_us=20722 checked=524288 selected=1
EX9 Vulkan layer=6 copied_bytes=0 slots=12
EX9 Vulkan layer=6 copied_bytes=0 slots=12
tokens=32 d=256 h=256 fused=0 max_abs=2.32831e-09 reference_peak=0.0159581
tokens=64 d=256 h=256 fused=0 max_abs=2.79397e-09 reference_peak=0.0162999
tokens=128 d=256 h=256 fused=1 max_abs=2.79397e-09 reference_peak=0.0168954
tokens=259 d=256 h=256 fused=0 max_abs=4.25708e-06 reference_peak=0.016741
tokens=256 d=256 h=256 fused=1 max_abs=3.72529e-09 reference_peak=0.0168954
tokens=128 d=2048 h=512 fused=0 max_abs=8.90195e-05 reference_peak=0.226995
Tests/portable94/gpu-peer.log
EX9 Vulkan subgroup=0 fused=1
EX9 Vulkan layer=6 copied_bytes=26050560 slots=12
EX9 Vulkan layer=6 fused_error=2.09517e-08 gpu_us=715282 cpu_parallel_us=26227 checked=524288 selected=1
EX9 Vulkan layer=6 copied_bytes=0 slots=12
```
