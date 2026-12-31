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
    tasks=n*8 if not routes else int(n>0)
    c.sendall(struct.pack('<13I',M,9,seq,2 if n else 1,layer,256,256,8,4,4,4,n,tasks))
    if n:
        x=struct.pack('<f',.01)+bytes([1]*256)+struct.pack('<16h',*([16]*16))
        c.sendall(b''.join(struct.pack('<IIf',i//8,routes.pop(0) if routes else i%8,1. if short else .125) for i in range(tasks))+bytes(512)+x*n)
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
                values=[]
                for i,(k,n) in enumerate(layers):
                    if i==1 and 'EX9_TEST_INIT_MS' in keys:time.sleep(.6)
                    values.append(exchange(c,i+4,k,n))
                if ref is None:return values[0]
                assert all(abs(v/ref-1)<.0001 for v in values),values
        finally:
            p.terminate();p.wait(timeout=5)
        log.seek(0)
        data=log.read().decode()
        for a,b in re.findall(r'resident=(\d+) budget=(\d+)',data):assert int(a)<=int(b)
        return data

routes=[]
short=False
ref=None
ref=scenario([(0,1)],EX9_GPU='off')
a=scenario([(0,1)]*3,EX9_GPU='on',EX9_WATCH_MS='300',EX9_TEST_INIT_MS='450',EX9_RETRY_MS='50')
assert 'watchdog timeout_ms=300' in a and 'Vulkan retry' in a and 'selected=1' in a,a
print('PASS watchdog, fallback and restart')
with tempfile.TemporaryDirectory() as cache:
    a=scenario([(0,1)]*10,EX9_GPU='auto',EX9_STATE_DIR=cache)
    assert a.count('samples=4,4')==1,a
    b=scenario([(0,1)],EX9_GPU='auto',EX9_STATE_DIR=cache)
    assert 'warm_hint layer=0' in b,b
    print('PASS initial selection and profile reload')
routes=[0,1,0,2,0,1]
short=True
c=scenario([(0,1)]*6,EX9_GPU='on',EX9_TEST_SLOTS='2',EX9_NO_IMPORT='1')
assert re.findall(r'copied_bytes=(\d+)',c)==['110592','110592','0','110592','0','110592'],c
print('PASS individual slot LRU')
"""Loopback integration with actual worker. No model or administrator access needed."""
import socket, struct, hashlib, subprocess, sys, time
from contextlib import contextmanager
MAGIC=0x39505845
FEATURE=0x31534d52
def header(seq,op,layer=0,neg=0):
    return struct.pack('<13I',MAGIC,9,seq,op,layer,256,256,8,4,5,6,0,neg)
sizes=[256*8*b for b in (144,176,210)]
base=[bytes([i])*n for i,n in enumerate(sizes)]
def reply(c,seq,items):
    tag,num,work,count=struct.unpack('<4I',c.recv(16,socket.MSG_WAITALL))
    assert (tag,num,count)==(MAGIC,seq,items)
    return work
def open_session():
    with socket.create_connection(('127.0.0.1',50778),timeout=6) as c:
        c.sendall(header(1,3,neg=FEATURE))
        assert reply(c,1,0)==FEATURE
        return c.detach()
def upload(layer,parts,expected,cut=None,corrupt=False,lost=False):
    data=b''.join(parts)
    with socket.socket(fileno=open_session()) as c:
        c.settimeout(6)
        c.sendall(header(2,4,layer)+b''.join(hashlib.sha256(p).digest() for p in parts))
        offset=reply(c,2,0)
        assert offset==expected,(offset,expected)
        part=data[offset:cut]
        if corrupt:part=part[:-1]+bytes([part[-1]^1])
        c.sendall(part)
        if cut or lost:
            c.shutdown(socket.SHUT_WR)
            while c.recv(64):pass
        elif corrupt:assert c.recv(16)==b''
        else:assert reply(c,2,8)==0
        print('layer',layer,'reused',offset,'sent',len(part))
@contextmanager
def worker():
    p=subprocess.Popen([sys.argv[1],'loop'],stderr=subprocess.DEVNULL)
    try:
        for i in range(100):
            assert p.poll() is None
            try:
                with socket.socket(fileno=open_session()):break
            except ConnectionRefusedError:time.sleep(.03)
        else:raise TimeoutError()
        yield
    finally:
        p.terminate();p.wait(timeout=5)

n=sum(sizes)
with tempfile.TemporaryDirectory() as cache:
    os.environ['EX9_STATE_DIR']=cache
    with worker():upload(0,base,0)
    with worker():upload(0,base,n)
    with open(Path(cache,'bank-0.bin'),'r+b') as f:f.seek(111);f.write(b'X')
    with worker():upload(0,base,0)
    print('PASS verified disk restart, rejection of damaged file')
