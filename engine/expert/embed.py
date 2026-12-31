"""Rebuild both embedded Vulkan shaders with glslc."""
from pathlib import Path
import struct,subprocess
root=Path(__file__).resolve().parent
for name,opts in [('gate',[]),('gate_sub',['--target-env=vulkan1.1','-DSUBGROUP'])]:
    data=subprocess.check_output(['glslc','-O',*opts,str(root/'gate.comp'),'-o','-'])
    (root/(name+'.inc')).write_text(',\n'.join(hex(n) for n, in struct.iter_unpack('<I',data))+'\n')
