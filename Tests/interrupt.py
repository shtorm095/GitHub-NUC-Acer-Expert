import os,subprocess,time,socket,struct
env=dict(os.environ,EX9_LINK='loop',EX9_THREADS='3',EX9_TEST='split')
def recv(c,n):
    b=bytearray()
    while len(b)<n:
        p=c.recv(n-len(b))
        if not p:raise EOFError
        b.extend(p)
    return b
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind(('127.0.0.1',50778));s.listen(1);s.settimeout(15)
    with open('interrupt.log','w') as f,subprocess.Popen(['../NUC/expert-test'],env=env,stdout=f,stderr=f) as proc:
        with s.accept()[0] as c:
            for op in [3,1,2]:
                h=struct.unpack('<13I',recv(c,52))
                assert h[3]==op,h
                if op==2:break
                if op==1:recv(c,h[5]*h[6]*h[7]//256*sum({4:144,5:176,6:210}[x] for x in h[8:11]))
                c.sendall(struct.pack('<4I',h[0],h[2],0,h[7]))
        assert proc.wait(45)==0
out=open('interrupt.log').read()
assert 'mode=fallback' in out and 'graph tests passed' in out
print('mid-request disconnect fallback passed')
