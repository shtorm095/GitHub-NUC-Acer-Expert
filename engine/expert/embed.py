import struct,pathlib
p=pathlib.Path(__file__).with_name('gate.spv')
p.with_suffix('.inc').write_text(',\n'.join(hex(n) for n, in struct.iter_unpack('<I',p.read_bytes())))
