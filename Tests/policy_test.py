"""Run extracted production search loop with deterministic fixtures. No network."""
import ast,json,sys,time,tempfile,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import manage as m
def check(src):
    code=m.patch(Path(src).read_bytes(),(m.HERE/'run.sh').read_bytes())
    tree=ast.parse(code)
    names={'expert_results','expert_key','expert_bound'}
    nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
    run=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='Run')
    nodes+=[x for x in run.body if isinstance(x,ast.FunctionDef) and x.name in ('tool_results','work_part','expert_original','start_batch','web_limit')]
    ctx=dict(json=json,time=time,SEARCH_NAMES=('web_search',),number_input=lambda *_:None,keep_sent=lambda *_:None,
             contextlib=__import__('contextlib'),api=lambda *a,**k:dict(modalities=dict(vision=False)))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'test-direct','exec'),ctx)
    def state():
        r=types.SimpleNamespace(s=dict(last='answer',e6_file=True,step=0,body=dict(messages=[],tools=[1],tool_choice='auto')),check_text='check',conv='fixture',fixing=False)
        r.start_batch=lambda chunk:None
        return r
    # Synthetic results can reach work_part before tool_group ever runs.
    ctx.update(WEB_STEP=10000,WEB_TEXT=5000,WEB_ALL=50000)
    def budget_case(expired):
        r=state()
        r.is_web=lambda name:True
        r.start_batch=types.MethodType(ctx['start_batch'],r)
        r.web_limit=types.MethodType(ctx['web_limit'],r)
        if expired:r.s['e6_started']=time.time()-400
        else:r.s['e6_done']=['old']
        def group(calls,start):
            r.start_batch(calls)
            for i,c in enumerate(calls):
                yield i,c,[dict(text='OK')],dict(failed=False)
        r.tool_group=group
        seq=[search('old'),search('new')]
        for i,c,parts,stats in ctx['tool_results'](r,seq):
            limit=min(r.web_left,r.web_limit())
            assert limit>0
            r.web_left-=len(parts[0]['text'])
            if expired:assert stats['failed'] and r.s['e6_limited']
            elif i==0:assert stats['duplicate']
            else:assert parts[0]['text']=='OK'
    r=state()
    batches=[]
    def group(calls,start):
        batches.append(len(calls))
        for i,c in enumerate(calls):
            yield i,c,[dict(text='OK')],dict(failed=False)
    r.tool_group=group
    def search(q):return dict(function=dict(name='web_search',arguments=json.dumps(dict(query=q))))
    budget_case(False)
    budget_case(True)
    calls=[search('ABC DEF'),search('ABC   DEF'),search('XYZ')]
    result=list(ctx['tool_results'](r,calls))
    assert batches==[2] and len(result)==3 and result[1][-1]['duplicate']
    for i in range(2):list(ctx['tool_results'](r,calls))
    ctx['expert_bound'](r)
    assert 'tools' not in r.s['body'] and batches==[2]
    r=state();r.web_share=10;r.web_left=10
    tries=[]
    def retry(calls,start):
        tries.append(start)
        yield 0,calls[0],[dict(text='timeout' if start==0 else 'ok')],dict(failed=start==0)
    r.tool_group=retry
    result=list(ctx['tool_results'](r,[search('retry')]*3))
    assert tries==[0,1] and result[0][-1]['failed'] and not result[1][-1]['failed'] and result[2][-1]['duplicate']
    assert "('e6_started','e6_done'" not in code.decode()
    for step,elapsed,stop in [(0,0,False),(0,361,True),(1,359,False),(2,361,True),(5,30,False),(6,30,True)]:
        r=state();r.s.update(step=step,e6_started=time.time()-elapsed)
        ctx['expert_bound'](r)
        assert ('tools' not in r.s['body'])==stop and ('tool_choice' not in r.s['body'])==stop
    r=state();r.s.update(step=8,e6_file=False);ctx['expert_bound'](r)
    assert 'tools' in r.s['body']
    r=state();r.s.update(step=6);r.save=lambda:None
    r.require_source=False;r.missed=lambda out:[];r.mend=lambda out:None
    r.turn=lambda:dict(finish='stop',content='Ответ',calls={1:search('late')})
    answers=[]
    r.finish=lambda out,calls:answers.append((out['content'],calls))
    ctx['work_part'](r,8192)
    assert len(answers)==1 and 'Лимит поиска' in answers[0][0] and not answers[0][1]
    print(Path(src).name,'OK: duplicate, identical rounds, time, step boundary, bypass, final response')
for src in sys.argv[1:]:check(src)
