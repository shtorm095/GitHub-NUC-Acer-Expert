"""Linux. Reuse an already validated pipeline across a stopped and resumed worker."""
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

env=dict(os.environ,EX9_LINK='loop',EX9_CHUNK='64',EX9_TEST='split',EX9_THREADS='3',EX9_GPU='auto',VK_DRIVER_FILES='/nonexistent/ex9-disabled.json',VK_ICD_FILENAMES='/nonexistent/ex9-disabled.json')
with tempfile.TemporaryDirectory() as d:
    log=Path(d,'server.log')
    args=[sys.argv[1],'-m',sys.argv[3]]+'--host 127.0.0.1 --port 18655 -t 3 -tb 3 -ngl 0 --no-repack --no-warmup --offline -c 512 -ub 256 -b 256 -np 1 --no-webui'.split()
    with process([sys.argv[2],'loop'],env,Path(d,'worker.log')) as w,process(args,env,log) as p:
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
        query()  # cold upload and initial validation
        first=query()
        assert 'mode=pipeline' in log.read_text() and w.poll() is None
        import signal
        offset=len(log.read_text())
        os.kill(w.pid,signal.SIGSTOP)
        try:
            assert os.WIFSTOPPED(os.waitpid(w.pid,os.WUNTRACED)[1])
            second=query()
            events=log.read_text()[offset:]
            assert 'EX9 rescue_interruptible' in events
            assert 'mode=late_local' in events and 'mode=busy_local' in events,events[-500:]
            assert 'mode=fallback' not in events and 'mode=pipeline' not in events
            print('Completion returned while worker stopped. Late',events.count('mode=late_local'),'busy',events.count('mode=busy_local'))
        finally:
            os.kill(w.pid,signal.SIGCONT)
        time.sleep(.25)
        offset=len(log.read_text())
        third=query()
        assert 'mode=pipeline' in log.read_text()[offset:],log.read_text()[offset:][-2400:]
        assert third[0]==first[0] and len(third[1])==24
        assert all(x[0]==y[0] and abs(x[1]-y[1])<.001 for x,y in zip(third[1],first[1]))
        assert len(first[0])==4 and first[0]==second[0]
        assert len(first[1])==len(second[1])==24
        assert [x[0] for x in first[1]]==[x[0] for x in second[1]]
        err=max(abs(x[1]-y[1]) for x,y in zip(first[1],second[1]))
        assert err<0.001
        print('Worker pause and recovery OK, tokens',first[0],'max logprob error',err)
