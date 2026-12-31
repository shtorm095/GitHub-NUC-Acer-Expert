"""Loopback worker, real Vulkan commands. Set VK_TEST_ROOT for software Vulkan."""
import os,sys,struct,socket,subprocess,tempfile,time,re
from pathlib import Path
M=0x39505845
def matrix(d):
    block=struct.pack('<ee',d,0)+bytes([1]*4+[0]*4+[1]*4+[17]*128)
    return block*(256*8)
def recvall(c,n):
    buf=bytearray()
    while len(buf)<n:
        chunk=c.recv(n-len(buf))
        if not chunk:raise EOFError()
        buf.extend(chunk)
    return buf
def exchange(c,seq,layer,n):
    tasks=n*8
    c.sendall(struct.pack('<13I',M,9,seq,2 if n else 1,layer,256,256,8,4,4,4,n,tasks))
    if n:
        x=struct.pack('<f',.01)+bytes([1]*256)+struct.pack('<16h',*([16]*16))
        c.sendall(b''.join(struct.pack('<IIf',i//8,i%8,.125) for i in range(tasks))+bytes(512)+x*n)
    else:c.sendall(matrix(.01)*2+matrix(.01*(1<<layer)))
    m,i,_,count=struct.unpack('<4I',recvall(c,16))
    assert (m,i,count)==(M,seq,n*256 if n else 8)
    if n:
        y=struct.unpack('<%df'%count,recvall(c,count*4))
        assert min(y)>0 and max(y)==min(y)
        return y[0]/(1<<layer)
def scenario(layers,**keys):
    env=dict(os.environ,EX9_VK_TEST='1',EX9_THREADS='3')
    env.update(keys)
    if 'VK_TEST_ROOT' in env:
        root=Path(env['VK_TEST_ROOT'])
        env.update(LD_LIBRARY_PATH=str(root/'lib/x86_64-linux-gnu'),VK_ICD_FILENAMES=str(root/'share/vulkan/icd.d/lvp_icd.json'))
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen([sys.argv[1],'loop'],env=env,stderr=log)
        try:
            for i in range(100):
                assert p.poll() is None
                try:
                    c=socket.create_connection(('127.0.0.1',50778),timeout=35)
                    break
                except OSError:time.sleep(.03)
            with c:
                for i in range(3):exchange(c,i+1,i,0)
                values=[exchange(c,i+4,k,n) for i,(k,n) in enumerate(layers)]
                if ref is None:return values[0]
                assert all(abs(v/ref-1)<.0001 for v in values),values
        finally:
            p.terminate();p.wait(timeout=5)
        log.seek(0)
        data=log.read().decode()
        for a,b in re.findall(r'resident=(\d+) budget=(\d+)',data):assert int(a)<=int(b)
        return data
ref=None
ref=scenario([(0,1)],EX9_GPU='off')
a=scenario([(0,1)]*9,EX9_GPU='auto')
assert re.search(r'selected=(-1|1|2) samples=4,4',a),a
print('PASS auto',re.search(r'selected=(-1|1|2) samples=4,4',a)[0],re.search('budget_ext=. host_import=.',a)[0],re.search('direct_w=. direct_x=.',a)[0])
b=scenario([(k,1) for k in [0,1,0,2,0,1]],EX9_GPU='on',EX9_VK_SPLIT='1',EX9_CACHE_LAYERS='2',EX9_NO_IMPORT='1')
assert 'split_error=' in b and 'selected=2' in b and re.findall(r'copied_bytes=(\d+)',b)==['884736','884736','0','884736','0','884736'],b
print('PASS Vulkan split, LRU retained layer 0 and reloaded layer 1')
c=scenario([(0,128),(0,1)],EX9_GPU='on',EX9_VK_TIMEOUT_MS='1')
assert 'fence status=2 limit_ms=1 quarantined' in c and c.count('EX9 Vulkan banks=')==1,c
print('PASS 1 ms fence timeout, CPU recovery on same and next request')
d=scenario([(0,1),(1,1),(0,1)],EX9_GPU='on',EX9_CACHE_MIB='1',EX9_NO_IMPORT='1')
assert 'evicted=0' in d and 'evicted=1' in d and d.count('copied_bytes=884736')==3,d
print('PASS 1 MiB memory cap')
