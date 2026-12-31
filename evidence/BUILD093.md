# Expert 0.9.3

Linux x86-64, GNU 14.2, llama.cpp b13368. Windows x64 helper cross-compiled with Zig. The Linux server references GLIBC_2.38. The target container has not been inspected.

- Launcher simulation checked stderr, EX9 log, KV switch and exit code. PowerShell files already have UTF-8 BOM. Network.ps1 is unchanged.
- With --kv-unified and LLAMA_KV_ROWS_DISABLE=1 the server reported the flag and ran the pipeline. Two synthetic banks acknowledged before the first prompt. Tested reconnection with the same worker.
- The graph test checks weight storage invalidation during a concurrent read. An unacknowledged upload allowed local inference. The auto GPU test forced an unavailable driver and observed interruptible rescue while the worker was stopped.
- Linux loopback with synthetic weights, CPU 64/128, Vulkan software llvmpipe and a 40-layer HTTP run. Old logs outside this report and deep93 are historical unless regenerated. No physical Windows, USB4, Iris Xe, Radeon, full-size GGUF or production Docker test. No speed claim.
- Outstanding from the checklist: on-device validation, persistent Vulkan weight storage, fused activation, subgroup shader changes and startup validation optimization. TCP_NODELAY is set. MTU and production ubatch remain unchanged.

```
version: 1.2.0-dev (build 13368, commit 7b923e60-expert093)
built with GNU 14.2.0 for Linux x86_64
PASS background staging and ACK before first prompt 0
pass 0 sent 3244032 reused 0
PASS background staging and ACK before first prompt 1
pass 1 sent 0 reused 3244032
PASS 12 completions, matching tokens and top-6, no weight payload on second connection
mid-request disconnect fallback passed
Inference completed before LOAD ACK. Bytes 1622016 tokens [10, 10, 10, 10]
Unacknowledged bank discarded, local result verified
EX9 layer=0 type=delta tokens=64 tasks=256 limit=4 pack_us=47 net_us=0 acer_us=0 local_us=1700 next_attention_hc_us=1238 prejoin_us=1718 boundary=0 overlap_us=0 compute_min_us=0 wait_us=0 poll_validate_us=143 rescue_us=1226 merge_us=41 mode=fallback
Deferred join fallback OK, tokens [10, 10, 10, 10] max logprob error 0.0
Completion returned while worker stopped. Late 1 busy 7
Worker pause and recovery OK, tokens [10, 10, 10, 10] max logprob error 0.0
EX9 graph tests passed
joined 426 late 28 busy 27
RPCs 328 compute overlap estimated positive 264 across layers 79
boundaries 98 positive overlap 87
HTTP OK
version: 1.2.0-dev (build 13368, commit 7b923e60-expert093)
built with GNU 14.2.0 for Linux x86_64
PASS PowerShell syntax (tree-sitter only)
PASS PowerShell syntax (tree-sitter only)
PASS PowerShell syntax (tree-sitter only)
Mode restoration OK in simulation
nuc_media.py success+restore OK
efe40c8ac47b9c6dc4dc88a076013d5687ff9f2e8094b069af316831b2a558ea  NUC/llama-server
1c4f7d97cc3d5095614560af8f068c5939d58f13e7b1f73dca78e6690bffa02e  NUC/expert-test
6c6017528525b6e63a5ddaca273b9028798f1fa084693c9355699e527e763bcd  NUC/run.sh
15368b7c3124660dbef5c3d64ab1cdebe975a7d21847a28af10d5c26f8dd157b  Acer/Acer09.exe
5ea7fb02cd29cfc835336c76524ad38bbdba5905494a753d55671382dc7522ab  Tests/worker
```
