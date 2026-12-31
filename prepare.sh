#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
checksum=$(cat vendor/SHA256)
cat vendor/source.part* | sha256sum | grep -Fx "$checksum  -" >/dev/null
# The archive excludes editable project files in engine/.
cat vendor/source.part* | tar -xzm -C engine
