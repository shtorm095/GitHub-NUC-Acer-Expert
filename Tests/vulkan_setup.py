"""Model Docker lifecycle and errors. Does not use administrator access."""
from pathlib import Path
import tempfile,sys,json,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import gpu as g
m=g.m
intel='GPU0:\n vendorID = 0x8086\n deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n deviceName = Intel'
node='/dev/dri/renderD128'
def denied(f):
    try:f()
    except RuntimeError:return
    raise AssertionError('unsafe operation accepted')
denied(lambda:g.verify(intel.replace('0x8086','0x1002')))
denied(lambda:g.verify(intel.replace('INTEGRATED_GPU','CPU')))
denied(lambda:g.verify(intel.replace('INTEGRATED_GPU','CPU')+'\n'+intel.replace('0x8086','0x1002')))
g.verify(intel)
g.verify(intel.replace('PHYSICAL_','VK_PHYSICAL_'))
g.verify(intel.replace('PHYSICAL_DEVICE_TYPE_',''))
old=dict(Id='aaa',Name='/'+m.ORIG,Image='sha256:abc',Config=dict(Entrypoint=['/bin/bash','/duo/run.sh'],Cmd=['-m','test.gguf','--path','/nuc-chat-page','--ui-mcp-proxy']),Mounts=[dict(Destination='/duo',Source=str(m.DUO),RW=False,Type='bind')],HostConfig=dict(RestartPolicy=dict(Name='always'),NetworkMode='bridge',GroupAdd=['44'],Binds=['/opt/nuc-media/duo:/duo:ro']),NetworkSettings=dict(Networks=dict(bridge={})),State=dict(Running=True))
spec=g.config(old,node,'108','new')
h=spec['HostConfig']
assert h['GroupAdd']==['108','44'] and old['HostConfig']['GroupAdd']==['44']
assert h['Devices']==[dict(PathOnHost=node,PathInContainer=node,CgroupPermissions='rw')]
assert h['Binds']==old['HostConfig']['Binds'] and spec['Cmd']==old['Config']['Cmd']
for key in ['Privileged','AutoRemove','PublishAllPorts','DeviceRequests']:
    bad=copy.deepcopy(old)
    bad['HostConfig'][key]=True
    denied(lambda:g.config(bad,node,'108','new'))
assert g.policy(dict(Name='on-failure',MaximumRetryCount=3))=='on-failure:3'
def lifecycle(fail):
    with tempfile.TemporaryDirectory() as d:
        g.journal=Path(d)/'state'
        m.STORE=Path(d)
        ctr={'aaa':copy.deepcopy(old)}
        def api(method,path,cfg):
            assert cfg['HostConfig']['RestartPolicy']['Name']=='no'
            ctr['bbb']=dict(Id='bbb',Name='/'+path.split('=')[1],State=dict(Running=False),HostConfig=cfg['HostConfig'])
            return dict(Id='bbb')
        def docker(op,*a):
            if op=='inspect':return json.dumps([ctr[a[-1]]])
            if op=='exec':
                if a[0]=='aaa' or fail=='probe':raise RuntimeError('probe')
                return intel
            if op=='update':ctr[a[1]]['policy']=a[0].split('=')[1]
            elif op=='rename':
                assert not any(c['Name']=='/'+a[1] for c in ctr.values())
                ctr[a[0]]['Name']='/'+a[1]
            elif op=='stop':ctr[a[-1]]['State']['Running']=False
            elif op=='start':
                if fail=='start' and a[0]=='bbb':raise RuntimeError('start')
                assert not any(c['State']['Running'] for c in ctr.values())
                ctr[a[0]]['State']['Running']=True
            else:raise AssertionError(op)
        def ready(app,s,k):
            if fail=='health' and k=='bbb':raise RuntimeError('health')
            assert m.inspect()['Id']==k
        m.docker=docker
        m.inspect=lambda:next(c for c in ctr.values() if c['Name']=='/'+m.ORIG)
        m.healthy=m.idle=lambda *a:None
        g.intel=lambda:(node,'108')
        g.prepare=lambda *a:'new'
        g.ready=ready
        app=dict(find_chat=lambda:(old,'local'),docker=api)
        if fail:
            try:g.setup(app)
            except RuntimeError as err:assert str(err)==fail
            else:raise AssertionError(fail)
        else:
            g.setup(app)
            assert m.inspect()['Id']=='bbb' and ctr['aaa']['policy']=='no'
            g.rollback(app,json.loads(g.journal.read_text()))
        assert m.inspect()['Id']=='aaa' and ctr['aaa']['State']['Running'] and ctr['aaa']['policy']=='always'
        assert not g.journal.exists() and not ctr['bbb']['State']['Running']
        print('PASS',fail or 'setup and undo')
for scenario in ('probe','start','health',None):lifecycle(scenario)
