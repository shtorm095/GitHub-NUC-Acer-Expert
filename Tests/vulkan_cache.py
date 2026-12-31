"""Loopback worker. Requires Vulkan. On Linux set VK_TEST_ROOT for Mesa llvmpipe."""
import os,sys,struct,socket,subprocess,tempfile,time,re
from pathlib import Path
M=0x39505845
def header(seq,op):
    n=int(op==2)
    return struct.pack('<13I',M,9,seq,op,0,256,256,8,4,4,4,n,n)
def ack(s,seq,count):
    m,i,_,n=struct.unpack('<4I',s.recv(16,socket.MSG_WAITALL))
    assert (m,i,n)==(M,seq,count)
def matrix(d):
    block=struct.pack('<ee',d,0)+bytes([1]*4+[0]*4+[1]*4+[17]*128)
    return block*(256*8)
def run(d):
    with socket.create_connection(('127.0.0.1',50778),timeout=30) as c:
        c.sendall(header(1,1)+matrix(.01)*2+matrix(d))
        ack(c,1,8)
        out=[]
        for i in [2,3]:
            c.sendall(header(i,2)+struct.pack('<IIf',0,2,1)+bytes(512)+struct.pack('<f',.01)+bytes([1]*256)+struct.pack('<16h',*([16]*16)))
            ack(c,i,256)
            y=struct.unpack('<256f',c.recv(1024,socket.MSG_WAITALL))
            assert min(y)>0 and max(y)==min(y)
            out.append(y[0])
        assert out[0]==out[1]
        return out[0]
for portable in (False,True):
    env=dict(os.environ,EX9_VK_TEST='1',EX9_GPU='on',EX9_NO_IMPORT='1',EX9_THREADS='3')
    env.pop('EX9_VK_PORTABLE',None)
    if portable:env['EX9_VK_PORTABLE']='1'
    if 'VK_TEST_ROOT' in env:
        root=Path(env['VK_TEST_ROOT'])
        env.update(LD_LIBRARY_PATH=str(root/'lib/x86_64-linux-gnu'),VK_ICD_FILENAMES=str(root/'share/vulkan/icd.d/lvp_icd.json'))
    with tempfile.TemporaryFile() as log:
        p=subprocess.Popen([sys.argv[1],'loop'],env=env,stderr=log)
        try:
            for i in range(100):
                assert p.poll() is None
                try:
                    with socket.create_connection(('127.0.0.1',50778),timeout=.1):break
                except OSError:time.sleep(.03)
            a,b=run(.01),run(.02)
            assert abs(b/a-2)<1e-5
        finally:
            p.terminate();p.wait(timeout=5)
        log.seek(0)
        data=log.read().decode()
        assert data.count('selected=1')==2,data
        assert re.findall('copied_bytes=([0-9]+)',data)==['110592','0','110592','0'],data
        if portable:assert 'subgroup=0' in data
        print('PASS',re.search('subgroup=.',data)[0],'cold 110592, warm 0, replacement 110592, warm 0, output ratio',b/a)
