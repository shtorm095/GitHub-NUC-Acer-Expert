"""Run real launcher and marker protocol in temporary directories without Docker."""
import os,subprocess as sp,sys,tempfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'NUC'))
import manage as m
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    source=(m.HERE/'run.sh').read_text().replace('/duo/expert09/',d+'/').replace('/tmp/expert09',d+'/expert09')
    (root/'mode').write_text('lan auto off\n')
    server=root/'llama-server'
    server.symlink_to('/bin/cat')
    source=source.replace('"$@" -ngl 0 --no-repack -ub 256','')
    proc=sp.Popen(['bash','-c',source],stdin=sp.PIPE,stdout=sp.DEVNULL,stderr=sp.PIPE)
    def docker(*a):
        args=list(a[2:])
        if args[0]=='/bin/bash':
            args[2]=args[2].replace('/proc/[0-9]*/exe',f'/proc/{proc.pid}/exe').replace('/duo/expert09/',d+'/')
        return sp.check_output(args,text=True)
    m.docker=docker
    try:
        for i in range(100):
            if (root/'expert09.log').exists():break
            time.sleep(.02)
        def emit(text):
            proc.stdin.write(text.encode());proc.stdin.flush()
            # Wait until cat drains its input before issuing the marker.
            for _ in range(500):
                if text.splitlines()[-1] in (root/'expert09.log').read_text():return
                time.sleep(.01)
            raise TimeoutError()
        _,events=m.capture('test',lambda:emit('EX9 layer=1 mode=pipeline\n'*1260+'EX9 end1\n'))
        assert m.participation(events)['pipeline']==1260
        _,events=m.capture('test',lambda:emit('EX9 layer=1 mode=fallback\nEX9 end2\n'))
        assert not m.participation(events)['used'] and m.participation(events)['fallback']==1
        assert 'pipeline_total=1260' in (root/'expert09.log').read_text()
        print('PASS two rotations and separate fallback request')
    finally:
        proc.stdin.close();proc.wait(timeout=10)
