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
with worker():
    upload(0,base,0,lost=True)
    upload(0,base,n)
    for i,cut in enumerate([12345,sizes[0]+53,n-7],1):
        upload(i,base,0,cut=cut)
        upload(i,base,cut)
        upload(i,base,n)
    changed=base[:2]+[base[-1][:-1]+b'!']
    upload(0,changed,0)
    upload(0,changed,n)
    upload(1,base,n)
    upload(4,base,0,corrupt=True)
    upload(4,base,sum(sizes[:2]))
    with socket.socket(fileno=open_session()) as c:
        c.settimeout(5)
        c.sendall(header(2,2,0))
        assert not c.recv(16)
with worker():
    upload(0,base,0)
print('PASS: reconnect, lost ACK, partial in all three matrices, changed weights, corrupt suffix, new worker')
