"""Model Docker states and injected failures in a temporary directory. No root or Docker."""
from pathlib import Path
import tempfile,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import manage as m
def getrun(b):
    node=next(n for n in m.ast.parse(b).body if isinstance(n,m.ast.Assign) and getattr(n.targets[0],'id',None)=='DUO_FILES')
    return m.gzip.decompress(m.base64.b64decode(m.ast.literal_eval(node.value)['run.sh']))
def test(path,fail,link):
    src=Path(path).read_bytes()
    orig=getrun(src)
    assert m.sha(orig)==m.VALID[m.sha(src)]
    with tempfile.TemporaryDirectory() as d:
        m.BASE=root=Path(d)
        m.DUO=root/'duo'; m.DUO.mkdir()
        m.STORE=root/'expert09-state';m.BIN=m.DUO/'expert09'
        m.APP=root/'nuc_media.py';m.RUN=m.DUO/'run.sh'
        m.APP.write_bytes(src);m.RUN.write_bytes(orig)
        obj=dict(Id='aaa',State=dict(Running=True),Config=dict(Entrypoint=['/bin/bash','/duo/run.sh'],Cmd=['-m','test.gguf','--path','/nuc-chat-page','--ui-mcp-proxy']),Mounts=[dict(Destination='/duo',Source=str(m.DUO),RW=False)],HostConfig=dict(RestartPolicy=dict(Name='always'),NetworkMode='bridge'))
        m.inspect=lambda:obj
        m.load_app=lambda:dict(find_chat=lambda:(obj,'local'))
        m.secure=lambda p:None
        m.healthy=m.idle=lambda *a:None
        m.engine=lambda i:True
        def pre(*a):
            if fail=='pre':raise RuntimeError('pre')
        def restart(*a):
            if fail=='restart' and m.APP.read_bytes()!=src:raise RuntimeError('restart')
        m.preflight=pre;m.restart=restart
        m.route=lambda chosen: m.need(chosen==link,"link mismatch")
        try:m.install([link,'auto','auto'])
        except RuntimeError as err:assert str(err)==fail
        else:
            assert not fail and getrun(m.APP.read_bytes())==m.RUN.read_bytes()==(m.HERE/'run.sh').read_bytes()
            info=json.loads((m.STORE/'state.json').read_text())
            assert info['stage']=='active'
            m.restore(info)
        assert m.RUN.read_bytes()==orig and m.APP.read_bytes()==src
        print(Path(path).name,link,fail or 'success+restore','OK')
assert sys.argv[1:]
for path in sys.argv[1:]:
    for link in ['solo','usb4']:
        for fail in ['pre','restart',None]:test(path,fail,link)
