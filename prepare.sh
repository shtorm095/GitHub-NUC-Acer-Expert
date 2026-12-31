#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
checksum=$(cat vendor/SHA256)
cat vendor/source.part* | sha256sum | grep -Fx "$checksum  -" >/dev/null
# The archive excludes editable project files in engine/.
cat vendor/source.part* | tar -xzm -C engine
# Copy-construct the cached vector into fresh storage (GCC 14 -Wnonnull).
python3 - <<'PY'
from pathlib import Path
src = Path("engine/src/llama-quant.cpp")
code = src.read_text()
old = "tc.candidates = tn->second.candidates;"
new = "tc.candidates = std::vector<type_scores>(tn->second.candidates);"
if code.count(old) != 1:
    raise SystemExit("Unexpected llama-quant.cpp cache implementation")
src.write_text(code.replace(old, new))
PY
