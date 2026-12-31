"""Two clients on the same live helper, overlapping sessions and reconnect."""
import socket,struct,subprocess,time,os
from pathlib import Path
worker=Path(__file__).resolve().with_name('Acer09.exe' if os.name=='nt' else 'worker')
def recv(s,n):
    b=b''
    while len(b)<n:
        v=s.recv(n-len(b))
        assert v
        b+=v
    return b
def header(seq,op):
    return struct.pack('<13I',0x39505845,9,seq,op,0,256,256,8,4,5,6,0,0)
def connect():
    s=socket.create_connection(('127.0.0.1',50778),timeout=4)
    s.sendall(header(1,3))
    assert struct.unpack('<4I',recv(s,16))==(0x39505845,1,0,0)
    return s
p=subprocess.Popen([str(worker),'loop'])
try:
    for _ in range(100):
        assert p.poll() is None
        try:
            a=connect()
            break
        except ConnectionRefusedError:time.sleep(.03)
    else: raise TimeoutError()
    with a,connect() as b:
        a.sendall(header(2,1))
        data=bytes(256*8*(144+176+210))
        b.sendall(header(2,1)+data)
        assert struct.unpack('<4I',recv(b,16))[-1]==8
        a.sendall(data)
        assert struct.unpack('<4I',recv(a,16))[-1]==8
        b.close()
        with connect():pass
    print('PASS simultaneous sessions, independent loads, reconnect')
finally:
    p.terminate();p.wait(timeout=10)
