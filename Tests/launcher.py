"""Verify the shipped launcher without accessing a running container."""
from pathlib import Path
import subprocess as sp, tempfile
base=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    source=(base/'NUC/run.sh').read_text().replace('/duo/expert09/',d+'/').replace('/tmp/expert09',d+'/expert09')
    (root/'mode').write_text('lan auto off\n')
    server=root/'llama-server'
    server.write_text("""#!/bin/bash
test "$LLAMA_KV_ROWS_DISABLE" = 1 || exit 1
echo 'EX9 test_line'
echo 'test diagnostic' >&2
exit 23
""")
    server.chmod(0o700)
    result=sp.run(['bash','-c',source],capture_output=True,text=True,timeout=10)
    assert result.returncode==23 and result.stderr=='test diagnostic\n',result
    assert 'EX9 test_line' in (root/'expert09.log').read_text()
    print('PASS launcher environment, stderr, EX9 log and exit status')
for p in (base/'Acer').glob('*.ps1*'):
    assert p.read_bytes().startswith(b'\xef\xbb\xbf'),p
print('PASS PowerShell UTF-8 BOM')
