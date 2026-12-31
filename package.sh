#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash prepare.sh
bash build.sh
bash engine/expert/build-worker.sh
cp build/bin/{llama-server,expert-test} NUC/
cp engine/out/Acer09.exe Acer/
cp engine/out/worker Tests/
(cd NUC && python3 refresh.py)
python3 - "$1" <<'PY'
import re,sys,hashlib
from pathlib import Path
assert re.fullmatch(r'[a-z_][a-z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*',sys.argv[1]),'Specify user@host'
d=hashlib.sha256(Path('Acer/Acer09.exe').read_bytes()).hexdigest().encode()
for f in ['START.cmd','Acer/Login.ps1']:
    b=Path(f+'.in').read_bytes()
    assert b'__WORKER_SHA__' in b
    Path(f).write_bytes(b.replace(b'__WORKER_SHA__',d).replace(b'__NUC__',sys.argv[1].encode()))
PY
