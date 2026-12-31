"""Repair already installed Expert 0.9.7 without restarting llama-server."""
import fcntl, json, os, runpy, time
from pathlib import Path

def repair(m):
    app, store = m['APP'], m['STORE']
    need, sha, put = m['need'], m['sha'], m['put']
    m['secure'](app)
    m['secure'](store)
    state = store/'state.json'
    info = json.loads(state.read_bytes())
    original = app.read_bytes()
    need(info['stage']=='active' and sha(original)==info['new'], 'Unexpected NUC Media state or file')
    before = b'        if not keep:run.start_batch(chunk)\n'
    anchor = b'        chunk=calls[start:start+8]\n'
    after = anchor+b'        run.start_batch(chunk)\n'
    if after in original and before not in original:
        print('web_left already fixed')
        return
    need(original.count(before)==original.count(anchor)==1 and after not in original, 'Unsupported search loop')
    updated = original.replace(before,b'').replace(anchor,after)
    compile(updated,str(app),'exec')
    media = m['load_app']()
    container, base = media['find_chat']()
    need(container['Id']==info['id'], 'Chat container changed')
    m['healthy'](media,base)
    m['idle'](media,base)
    backup = store/('before-web-left-'+str(time.time_ns()))
    backup.mkdir(mode=0o700)
    put(backup/'nuc_media.py',original,0o600)
    put(backup/'state.json',state.read_bytes(),0o600)
    print('Backup:',backup,flush=True)
    mode = app.stat().st_mode & 0o777
    def restart():
        m['cmd']('/usr/bin/systemctl','restart','nuc-media.service')
        for _ in range(25):
            try:
                m['healthy'](m['load_app'](),base)
                return
            except (OSError,RuntimeError,media['http'].client.HTTPException):
                time.sleep(1)
        raise RuntimeError('NUC Media health check failed')
    need(app.read_bytes()==original,'File changed')
    try:
        put(app,updated,mode)
        m['save'](dict(info,new=sha(updated)))
        restart()
    except BaseException:
        put(app,original,mode)
        m['save'](info)
        restart()
        raise
    print('web_left OK | NUC Media healthy')

if __name__=='__main__':
    with open('/run/lock/nuc-expert09.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        repair(runpy.run_path('/opt/nuc-media/expert09-state/manage.py'))
