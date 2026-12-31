"""Exercise the menu 8 control flow with simulated model responses."""
from pathlib import Path
import tempfile,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import manage as m
with tempfile.TemporaryDirectory() as d:
    m.STORE=m.BIN=Path(d)
    f=m.STORE/'mode'
    original=b'usb4 auto off\n'
    f.write_bytes(original)
    m.idle=lambda *args:None
    m.capture=lambda ident,request:(request(),'EX9 layer=1 mode=pipeline')
    def post(url,body,headers,timeout):
        request=json.loads(body)
        assert not request['cache_prompt'] and len(request['prompt'])==512
        return 200,json.dumps(dict(timings=dict(prompt_ms=0,prompt_n=512,predicted_n=16,predicted_per_second=0),tokens=[1]*16))
    for fail in [True,False]:
        modes=[]
        def reboot(info,app):
            modes.append(f.read_bytes().split()[0])
            if fail and len(modes)==1: raise RuntimeError('injected')
        m.restart=reboot
        try:m.benchmark({'id':'test','base':'test'},{'http_get':post})
        except RuntimeError as err:assert str(err)=='injected' and fail
        else:assert not fail and json.loads((m.STORE/'benchmark.json').read_text())['used']
        assert modes==[b'solo',b'usb4'] and f.read_bytes()==original
print('Mode restoration OK in simulation')
