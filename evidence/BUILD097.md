# Expert 0.9.7 local validation

Linux x86-64 build of llama-server, expert-test and worker. Cross-compiled Windows x86-64 Acer09.exe and VulkanProbe.exe using Zig. Windows runtime is a separate CI job.

- Two live clients with independent uploads and reconnect on loopback passed.
- A fresh server reused 3,244,032 bytes and sent zero weight payload on the second connection. Twelve completions matched the reference checks.
- Offline, preflight, CPU 64/128, disconnect, stalled upload, paused helper and fallback checks passed.
- Forty-layer synthetic HTTP graph completed. Maximum top-six log probability difference 0.00053835 in the recorded run, within the 0.001 limit.
- Vulkan graph tests ran with Mesa software Vulkan, including solo mode. No physical GPU throughput claim.
- Capture test counted 1,260 pipeline events across two log rotations and rejected a fallback-only sample. Docker invocation was substituted locally.
- Installer and search tests used two external NUC Media source snapshots. Network tests used a simulated network manager. No changes were made to a physical machine.

The CI suite builds the project and runs the portable subset. Actual network changes, Windows sign-in, USB4, physical GPUs and the full model require deployment checks.
