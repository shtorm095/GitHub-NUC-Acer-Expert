"""Simulate networkd in a temporary directory. Never reconfigure the host."""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import manage as m
with tempfile.TemporaryDirectory() as d:
    base=Path(d)
    m.Path=lambda s:base/Path(s).name
    m.time.sleep=lambda _:None
    dev='enp100s0'
    resolved=True
    default=False
    def cmd(*a):
        if a==('ip','-j','link','show'):return json.dumps([dict(ifname=dev,flags=['LOWER_UP'])])
        if 'default' in a:return 'default' if default else ''
        if a==('ip','-j','-4','addr'):return '[]'
        if a[0]=='systemctl':return 'active'
        if a[0]=='networkctl':return ''
        if 'addr' in a:return '10.77.77.1/30' if resolved else ''
        if 'get' in a:return json.dumps([dict(dev=dev,prefsrc='10.77.77.1')])
        raise AssertionError(a)
    m.cmd=cmd
    for default,resolved in ((True,True),(False,False),(False,True)):
        try:m.configure_link('lan')
        except RuntimeError:assert default or not resolved
        else:assert resolved and not default
        path=base/'05-nuc-expert09-enp100s0.network'
        assert path.exists()==(not default and resolved)
    assert 'Address=10.77.77.1/30' in path.read_text() and 'Gateway=' not in path.read_text()
    m.configure_link('lan')
    print('PASS Ethernet profile, default route protection, rollback, repeat')
