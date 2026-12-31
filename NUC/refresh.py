import hashlib,pathlib
p=pathlib.Path('manage.in')
files={f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() for f in ('llama-server','expert-test','run.sh')}
p.with_name('manage.py').write_text(p.read_text().replace('__FILES__',repr(files)))
