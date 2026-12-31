set -eu
V=${VK_TEST_ROOT:?set VK_TEST_ROOT to Mesa prefix}
export LD_LIBRARY_PATH=$V/lib/x86_64-linux-gnu VK_ICD_FILENAMES=$V/share/vulkan/icd.d/lvp_icd.json EX9_GPU=on EX9_VK_TEST=1 EX9_LINK=loop EX9_TEST=split EX9_THREADS=3 EX9_CHUNK=64
./worker loop >gpu-peer.log 2>&1 & p=$!
trap 'kill $p' EXIT; sleep .2
../NUC/expert-test >gpu-host.log 2>&1
for log in gpu-host.log gpu-peer.log; do
    grep -q 'fused=1' "$log"
    grep -q 'copied_bytes=0 ' "$log"
    grep -q 'fused_error=.*selected=1' "$log"
    if grep -q 'Vulkan unavailable' "$log"; then exit 1; fi
done
grep -q 'graph tests passed' gpu-host.log
