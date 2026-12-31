"""Delay LOAD acknowledgement until inference returns on a cold model."""
import json, os, sys, tempfile, time, subprocess as sp
from pathlib import Path
from urllib.request import urlopen, Request
from contextlib import contextmanager

@contextmanager
def process(args,env,log):
    with open(log,'w') as stream:
        p=sp.Popen(args,env=env,stdout=stream,stderr=stream)
        try:
            yield p
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=3)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()

def call(path, body=None):
    req=Request('http://127.0.0.1:18655/'+path,body,{'Content-Type':'application/json'})
    with urlopen(req,timeout=60) as res:
        return json.load(res)

env=dict(os.environ,EX9_LINK='loop',EX9_CHUNK='64',EX9_TEST='split',EX9_THREADS='3',EX9_GPU='off')
with tempfile.TemporaryDirectory() as d:
    log=Path(d,'server.log')
    args=[sys.argv[1],'-m',sys.argv[3]]+'--host 127.0.0.1 --port 18655 -t 3 -tb 3 -ngl 0 --no-repack --no-warmup --offline -c 512 -ub 256 -b 256 -np 1 --no-webui'.split()
    import socket,struct
    from concurrent.futures import ThreadPoolExecutor
    def read(conn,n):
        data=bytearray()
        while len(data)<n:
            part=conn.recv(n-len(data))
            if not part:raise EOFError()
            data.extend(part)
        return data
    with socket.socket() as listener,process(args,env,log) as p:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        listener.bind(('127.0.0.1',50778))
        listener.listen(1)
        listener.settimeout(15)
        for i in range(150):
            if p.poll() is not None: raise RuntimeError(log.read_text()[-1200:])
            try:
                if call('health')['status']=='ok':break
            except OSError:pass
            time.sleep(.1)
        else: raise TimeoutError()
        body=json.dumps(dict(prompt=[4,6,9,10]*64,n_probs=6,n_predict=4,ignore_eos=True,temperature=0,cache_prompt=False,return_tokens=True)).encode()
        def query():
            r=call('completion',body)
            return r['tokens'],[(v['id'],v['logprob']) for x in r['completion_probabilities'] for v in x['top_logprobs']]
        with ThreadPoolExecutor(1) as pool:
            result=pool.submit(query)
            with listener.accept()[0] as c:
                c.settimeout(10)
                ping=struct.unpack('<13I',read(c,52))
                assert ping[3]==3
                c.sendall(struct.pack('<4I',ping[0],ping[2],0,0))
                h=struct.unpack('<13I',read(c,52))
                assert h[3]==1
                n=h[5]*h[6]*h[7]//256*sum({4:144,5:176,6:210}[x] for x in h[8:11])
                read(c,n)
                tokens,probs=result.result(timeout=15)
                lines=log.read_text()
                assert len(tokens)==4 and len(probs)==24
                assert lines.count('load_async')==1 and 'mode=loading_local' in lines
                assert 'load_commit' not in lines and 'load_failure' not in lines
                print('Inference completed before LOAD ACK. Bytes',n,'tokens',tokens)
        # Disconnection discards staged state. Output must still be identical.
        time.sleep(.1)
        new,top=query()
        assert new==tokens and len(top)==len(probs)
        assert all(x[0]==y[0] and abs(x[1]-y[1])<.001 for x,y in zip(top,probs))
        assert 'load_failure' in log.read_text()
        print('Unacknowledged bank discarded, local result verified')
