import re,os,sys,subprocess as sp,time,tempfile,urllib.request as req,json
from pathlib import Path
from contextlib import contextmanager
@contextmanager
def run(args,env,log):
    with open(log,'w') as f:
        p=sp.Popen(args,env=env,stdout=f,stderr=f)
        try:yield p
        finally:
            if sys.exc_info()[0]: print(log.read_text()[-2400:])
            p.terminate()
            try:p.wait(4)
            except sp.TimeoutExpired:p.kill();p.wait()
def call(path,body=None):
    with req.urlopen(req.Request('http://127.0.0.1:18652/'+path,body,{'Content-Type':'application/json'}),timeout=120) as r:
        return r.read()
report_only='--report-only' in sys.argv
violations=0
deep='--deep' in sys.argv
wide='--wide' in sys.argv
edges='--edges' in sys.argv or wide
qas='--qsa' in sys.argv or deep
sizes=[257,300,383,384,445,511,512] if wide else [32,33,39,47,48,52,63,64,65,68,69,95,96,98,99,100,129,131,163,165,191,193,221,255,255,255] if edges else []
modes=[('solo',64),('split',64),('split',128)] if deep or edges else [('solo',64),('auto',64),('split',64),('split',128),('adaptive','auto')]
if deep: modes.append(('auto',64))
modes=[('solo',64),('adaptive','auto')]
ref={}
with tempfile.TemporaryDirectory() as d:
    Path(d,'index.html').write_text('expert-fixture')
    env=dict(os.environ,EX9_THREADS='3',EX9_GPU='auto',EX9_VK_TEST='1',EX9_RETUNE='2',EX9_REPROBE='1')
    env.pop('EX9_TEST',None)
    with run([sys.argv[2],'loop'],env,Path('peer.log')) as w:
        for mode,chunk in modes:
            config=dict(env,EX9_LINK='solo' if mode=='solo' else 'loop',EX9_CHUNK=str(chunk))
            if mode=='split':config['EX9_TEST']='split'
            log=Path(d,'server.log')
            args=[sys.argv[1],'-m',sys.argv[3]]+'--host 127.0.0.1 --port 18652 -t 3 -tb 3 -ngl 0 --no-repack --no-warmup --offline -c 512 -ub 256 -b 256 -np 1 --ui-mcp-proxy --path'.split()+[d]
            if wide:
                for flag,value in [('-c','1024'),('-b','512'),('-ub','512')]:args[args.index(flag)+1]=value
            with run(args,config,log) as p:
                for i in range(150):
                    if p.poll() is not None:raise RuntimeError(log.read_text()[-1600:])
                    try:
                        if json.loads(call('health'))['status']=='ok':break
                    except OSError:pass
                    time.sleep(.1)
                else:raise TimeoutError()
                assert b'expert-fixture' in call('') and json.loads(call('slots'))[0]['is_processing']==False
                assert w.poll() is None
                for i in range(len(sizes) if edges else (6 if mode!='solo' else 2) if deep else 18 if mode=='adaptive' else 6 if mode=='split' else 3):
                    prompt=([4,6,9,10]*64,[(j*31+17)%252+3 for j in range(256)], [44,77,82,27]*64+[29]*89)[i%(2 if deep else 3)]
                    if edges: prompt=[100+(j+i)%20 for j in range(sizes[i])]
                    body=json.dumps(dict(prompt=prompt,n_probs=6,n_predict=4,ignore_eos=True,temperature=0,cache_prompt=False,return_tokens=True)).encode()
                    r=json.loads(call('completion',body))
                    probs=[(v['id'],v['logprob']) for x in r['completion_probabilities'] for v in x['top_logprobs']]
                    if mode=='solo': ref[i]=(r['tokens'],probs)
                    expected,base=ref[i if edges else i%(2 if deep else 3)]
                    err=max(abs(x[1]-y[1]) for x,y in zip(probs,base))
                    print('top6 max logprob error',err)
                    assert len(probs)==len(base)==24
                    same_top = [x[0] for x in probs]==[x[0] for x in base]
                    same_tokens = len(expected)==4 and r['tokens']==expected
                    if not (same_top and same_tokens and err<0.001):
                        violations+=1
                        print('FAIL',mode,chunk,'i',i,'top6_match',same_top,'tokens_match',same_tokens,'reference',expected,flush=True)
                        if not report_only: raise AssertionError('Numerical mismatch')
                    print(mode,chunk,r['tokens'],flush=True)

            lines=[s for s in log.read_text().splitlines() if s.startswith('EX9')]
            Path('http-'+mode+str(chunk)+'.txt').write_text('\n'.join(lines)+'\n')
            if mode=='split' or (mode=='auto' and deep):
                assert not any('fallback' in line for line in lines),lines[-10:]
                stats=[dict(re.findall(r'(\w+)=(\w+)',s)) for s in lines if 'mode=pipeline' in s]
                cross=[x for x in stats if x['boundary']=='1']
                joins=[dict(re.findall(r'(\w+)=(\w+)',s)) for s in lines if 'boundary=' in s]
                assert all(x['wait_us']=='0' for x in joins)
                if mode=='split':
                    assert any(x['mode']=='calibrate_async' for x in joins)
                    if edges and not wide:assert any(int(x['tokens'])==16 for x in joins)
                print('joined',len(joins),'late',sum('late' in x['mode'] for x in joins),'busy',sum('busy_local' in s for s in lines))
                for x in stats:
                    assert 0<int(x['next_attention_hc_us'])<=int(x['prejoin_us'])
                    assert 0<=int(x['overlap_us'])<=min(int(x['net_us']),int(x['next_attention_hc_us']))
                    assert 0<=int(x['compute_min_us'])<=min(int(x['acer_us']),int(x['overlap_us']))
                    assert int(x['compute_min_us'])==max(0,min(int(x['overlap_us']),int(x['acer_us'])-int(x['net_us'])+int(x['overlap_us'])-2))
                print('RPCs',len(stats),'compute overlap estimated positive',sum(int(x['compute_min_us'])>0 for x in stats),'across layers',sum(int(x['compute_min_us'])>0 for x in cross))
                n_layers=40 if deep else 3
                if not edges and mode=='split':
                    assert {int(x['layer']) for x in cross}==set(range(n_layers-1)),cross
                print('boundaries',len(cross),'positive overlap',sum(int(x['overlap_us'])>0 for x in cross),flush=True)
                if qas and mode=='split':
                    pools=[dict(re.findall(r'(\w+)=(\w+)',s)) for s in lines if s.startswith('EX9 qsa ')]
                    assert any(int(x['first'])>0 and int(x['pools'])>0 for x in pools),pools[-5:]
                    for layer in set(x['layer'] for x in pools):
                        count=total=0
                        for x in (x for x in pools if x['layer']==layer):
                            if int(x['first'])==0:
                                assert count==total
                                count,total=0,int(x['total'])
                            count+=int(x['pools'])
                        assert count==total
            if mode=='split':assert all(any('mode=pipeline' in s and 'type='+k in s for s in lines) for k in ['delta','full']),lines[-6:]
            if mode=='adaptive':assert any('selected_chunk=' in s for s in lines),lines[-6:]
            if mode=='solo':assert not any('mode=pipeline' in s or 'mode=split' in s for s in lines)
            if mode!='solo':assert any('validated' in s for s in lines)
if violations: raise SystemExit('FAIL numerical checks: '+str(violations))
print('HTTP OK')

data=Path('http-adaptiveauto.txt').read_text()
assert 'retune_chunk' in data and data.count('selected_chunk=')>=2
assert 'samples=4,4' in data
print('PASS chunk reselection, import hits',data.count('direct_w=1'),'peer reprobes',data.count('peer_reprobe'))
