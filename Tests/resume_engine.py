import re
"""Linux. Keep Acer running and reconnect from a fresh server."""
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

env=dict(os.environ,EX9_LINK='loop',EX9_CHUNK='64',EX9_TEST='split',EX9_THREADS='3',EX9_GPU='off',LLAMA_KV_ROWS_DISABLE='1')
with tempfile.TemporaryDirectory() as d:
    log=Path(d,'server.log')
    args=[sys.argv[1],'-m',sys.argv[3]]+'--host 127.0.0.1 --port 18655 -t 3 -tb 3 -ngl 0 --verbosity 4 --kv-unified --no-repack --no-warmup --offline -c 512 -ub 256 -b 256 -np 1 --no-webui'.split()
    def run(pass_id):
        log=Path(d,'server'+str(pass_id)+'.log')
        with process(args,env,log) as p:
            for i in range(150):
                if p.poll() is not None: raise RuntimeError(log.read_text()[-1200:])
                try:
                    if call('health')['status']=='ok':break
                except OSError:pass
                time.sleep(.1)
            else: raise TimeoutError()
            for _ in range(500):
                if 'EX9 preload_complete' in log.read_text():break
                time.sleep(.01)
            cold=log.read_text()
            assert 'LLAMA_KV_ROWS_DISABLE set' in cold,cold[-1800:]
            assert 'EX9 preload_complete' in cold and cold.count('EX9 load_staged')==2 and cold.count('EX9 load_commit')==2,cold[-1200:]
            print('PASS background staging and ACK before first prompt',pass_id,flush=True)
            body=json.dumps(dict(prompt=[4,6,9,10]*64,n_probs=6,n_predict=4,ignore_eos=True,temperature=0,cache_prompt=False,return_tokens=True)).encode()
            def query():
                r=call('completion',body)
                return r['tokens'],[(v['id'],v['logprob']) for x in r['completion_probabilities'] for v in x['top_logprobs']]

            results=[query() for _ in range(6)]
            text=log.read_text()
            assert 'mode=pipeline' in text and 'weight_resume=1' in text,text[-1500:]
            banks=re.findall(r'layer=(\d+) resident=\d+ preload_us=\d+ reused_bytes=(\d+) sent_bytes=(\d+)',text)
            # Only the final position reaches the last FFN, so layer 2 stays local.
            assert len(banks)==2 and {int(x[0]) for x in banks}=={0,1},banks
            sent=sum(int(x[2]) for x in banks)
            reused=sum(int(x[1]) for x in banks)
            print('pass',pass_id,'sent',sent,'reused',reused,flush=True)
            assert (sent==0 and reused>0) if pass_id else (sent>0 and reused==0)
            return results,sent+reused
    with process([sys.argv[2],'loop'],env,Path(d,'worker.log')) as w:
        first,n=run(0)
        second,k=run(1)
        assert k==n and w.poll() is None
        for (x,a),(y,b) in zip(first,second):
            assert len(x)==4 and x==y and len(a)==len(b)==24
            assert all(i==j and abs(u-v)<0.001 for (i,u),(j,v) in zip(a,b))
        print('PASS 12 completions, matching tokens and top-6, no weight payload on second connection')
