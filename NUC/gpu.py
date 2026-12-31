"""Provision Intel Vulkan in an isolated Docker image. No host package changes."""
import copy, json, os, re, stat, time, subprocess, sys
from pathlib import Path
import runpy, types
m=types.SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().with_name("manage.py")),run_name="manage"))

journal = m.BASE / 'expert09-vulkan.json'
cli = '/usr/bin/docker'
def intel():
    nodes = []
    for path in sorted(Path('/dev/dri').glob('renderD*')):
        dev = Path('/sys/class/drm') / path.name / 'device'
        if (dev/'vendor').read_text().strip() != '0x8086':
            continue
        if not (dev/'driver').exists() or (dev/'driver').resolve().name not in ('i915','xe'):
            continue
        st = path.lstat()
        if stat.S_ISCHR(st.st_mode):
            nodes.append((str(path),str(st.st_gid)))
    m.need(len(nodes)==1,'Нужен один Intel renderD* с драйвером i915 или xe. Проверьте BIOS и ядро Ubuntu.')
    return nodes[0]

def config(i,node,gid,image):
    h = copy.deepcopy(i['HostConfig'])
    c = copy.deepcopy(i['Config'])
    m.need(h['NetworkMode']=='bridge' and set(i['NetworkSettings']['Networks'])=={'bridge'},'Нужен стандартный bridge')
    m.need(not any(h.get(k) for k in ('AutoRemove','Privileged','VolumesFrom','PublishAllPorts','Links','DeviceRequests','DeviceCgroupRules')),'Особая конфигурация Docker. Оставляю исходный контейнер.')
    m.need(all(b.get('HostPort','') not in ('','0') for v in (h.get('PortBindings') or {}).values() for b in v or []),'Динамические порты не поддержаны')
    m.need(not any(e.startswith(('EX9_VK_TEST=','VK_ICD_FILENAMES=','VK_DRIVER_FILES=')) for e in c.get('Env') or []),'Уберите переопределение Vulkan')
    mounts = h.get('Mounts') or []
    m.need(all(x.get('Type')=='bind' for x in mounts),'Поддерживаются только bind-монтажи')
    for x in i['Mounts']:
        m.need(x['Type']=='bind' and not x['Destination'].startswith('/dev'), 'Неподдерживаемый том '+x['Destination'])
    devices = h.get('Devices') or []
    m.need(all(d['PathOnHost']==d['PathInContainer']==node for d in devices),'Уже настроены другие устройства')
    h['Devices']=[dict(PathOnHost=node,PathInContainer=node,CgroupPermissions='rw')]
    h['GroupAdd']=sorted(set(h.get('GroupAdd') or [])|{gid})
    h['RestartPolicy']={'Name':'no'}
    if c.get('Hostname')==i['Id'][:12]: c.pop('Hostname')
    c.update(Image=image,HostConfig=h)
    return c

def verify(summary):
    for gpu in re.split(r'(?m)^\s*GPU\d+\s*:',summary):
        if (re.search(r'vendorID\s*=\s*0x8086\b',gpu,re.I) and
            re.search(r'deviceType\s*=\s*(?:(?:VK_)?PHYSICAL_DEVICE_TYPE_)?INTEGRATED_GPU',gpu)):
            print('Intel Vulkan OK',next((s.strip() for s in gpu.splitlines() if 'deviceName' in s),''),flush=True)
            return
    raise RuntimeError('vulkaninfo не обнаружил встроенную Intel GPU')

def prepare(i,node,gid):
    image=i['Image']
    config(i,node,gid,image)
    def probe(img):
        user=i['Config'].get('User') or '0'
        verify(m.cmd(cli,'run','--rm','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges',
                     '--user',user,'--device',node+':'+node+':rw','--group-add',gid,
                     '--entrypoint','/usr/bin/vulkaninfo',img,'--summary',timeout=50))
    try:
        probe(image)
        return image
    except (RuntimeError,subprocess.TimeoutExpired):
        print('Установка Mesa, libvulkan1 и vulkan-tools в отдельном образе Docker…',flush=True)
    spec=json.loads(m.docker('image','inspect',image))[0]['Config']
    m.need(not spec.get('Volumes'),'Образ с автоматическими томами не поддержан')
    script="""set -eu
. /etc/os-release
case "$ID" in ubuntu|debian) ;; *) echo 'Only Debian or Ubuntu' >&2; exit 1;; esac
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=2 -o APT::Update::Error-Mode=any update
apt-get install --no-install-recommends --no-remove -y libvulkan1 mesa-vulkan-drivers vulkan-tools
apt-get clean"""
    temp=m.docker('create','--user','0','--entrypoint','/bin/sh',image,'-c',script).strip()
    try:
        m.cmd(cli,'start','-a',temp,timeout=900)
        m.need(m.docker('inspect','--format','{{.State.ExitCode}}',temp).strip()=='0','Ошибка установки Mesa')
        img=m.cmd(cli,'commit',temp,timeout=300).strip()
    finally:
        m.docker('rm','-f',temp)
    probe(img)
    return img

def policy(p):
    name=p.get('Name') or 'no'
    retries=p.get('MaximumRetryCount',0)
    return name+(':'+str(retries) if name=='on-failure' and retries else '')

def update_id(old,new):
    f=m.STORE/'state.json'
    if f.exists():
        m.secure(m.STORE); m.secure(f)
        data=json.loads(f.read_text())
        if data['stage']=='active' and data['id']==old:
            data['id']=new
            m.save(data)

def ready(app,s,ident):
    app['wait_chat'](s['base'],ident)
    m.need(m.inspect()['Id']==ident,'Контейнер изменился')
    m.cmd('/usr/bin/systemctl','restart','nuc-media.service')
    for attempt in range(25):
        try:
            m.healthy(app,s['base'])
            return
        except Exception:
            if attempt==24: raise
            time.sleep(1)

def rollback(app,s):
    old,new=s['old'],s['new']
    orig=json.loads(m.docker('inspect','--type=container',old))[0]
    m.need(orig['Name'] in ('/'+m.ORIG,'/'+s['spare']),'Резервная копия переименована')
    candidate=json.loads(m.docker('inspect','--type=container',new))[0]
    m.need(candidate['Name'] in ('/'+m.ORIG,'/'+s['temp']),'Новый контейнер изменился')
    m.docker('update','--restart=no',new)
    if candidate['State']['Running']:m.docker('stop','-t','40',new)
    if candidate['Name']=='/'+m.ORIG:m.docker('rename',new,s['temp'])
    if orig['Name']!='/'+m.ORIG:m.docker('rename',old,m.ORIG)
    m.docker('update','--restart='+s['policy'],old)
    if not orig['State']['Running']:m.docker('start',old)
    ready(app,s,old)
    update_id(new,old)
    journal.unlink()
    print('Исходный контейнер восстановлен. Остановленная копия сохранена:',s['temp'])

def setup(app):
    m.need(not journal.exists(),'Есть сохранённая настройка. Для возврата используйте G → 3.')
    i=m.inspect()
    policy0=m.check_container(i)
    current,base=app['find_chat']()
    old=i['Id']
    m.need(current['Id']==old,'Другой контейнер')
    m.healthy(app,base);m.idle(app,base)
    node,gid=intel()
    try:
        verify(m.docker('exec',old,'/usr/bin/vulkaninfo','--summary'))
        return
    except RuntimeError:pass
    image=prepare(i,node,gid)
    spec=config(i,node,gid,image)
    suffix=str(time.time_ns())
    temp=m.ORIG+'-vk-'+suffix
    spare=m.ORIG+'-before-vk-'+suffix
    new=app['docker']('POST','/containers/create?name='+temp,spec)['Id']
    s=dict(old=old,new=new,temp=temp,spare=spare,base=base,policy=policy(policy0),active=False)
    m.need(m.inspect()['Id']==old,'Контейнер изменился')
    m.idle(app,base)
    m.put(journal,json.dumps(s).encode(),0o600)
    try:
        m.docker('update','--restart=no',old)
        m.docker('stop','-t','40',old)
        m.docker('rename',old,spare)
        m.docker('rename',new,m.ORIG)
        m.docker('start',new)
        verify(m.docker('exec',new,'/usr/bin/vulkaninfo','--summary'))
        ready(app,s,new)
        m.docker('update','--restart='+s['policy'],new)
        update_id(old,new)
        s['active']=True
        m.put(journal,json.dumps(s).encode(),0o600)
        print('Vulkan доступен в Docker. Исходный контейнер сохранён:',spare)
    except BaseException:
        print('Сбой переключения. Возвращаю исходный контейнер.',flush=True)
        rollback(app,s)
        raise

def main(op):
    m.need(os.geteuid()==0,'Нужен sudo')
    m.secure(m.BASE)
    lock=os.open('/run/lock/nuc-expert09.lock',os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    m.fcntl.flock(lock,m.fcntl.LOCK_EX|m.fcntl.LOCK_NB)
    app=m.load_app()
    if op=='setup': return setup(app)
    m.need(op=='undo' and journal.is_file(),'Нет сохранённого контейнера')
    m.secure(journal)
    s=json.loads(journal.read_text())
    if s['active']:
        i=m.inspect()
        m.need(i['Id']==s['new'],'Текущий контейнер изменился')
        if i['State']['Running']:m.idle(app,s['base'])
    rollback(app,s)

if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as e:sys.exit('Vulkan: '+str(e))
