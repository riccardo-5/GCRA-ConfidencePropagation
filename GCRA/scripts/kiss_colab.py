from google.colab import drive
from pathlib import Path
import tempfile, subprocess, hashlib, sys, json, shutil, datetime

drive.mount('/content/drive')
base = Path('/content/drive/MyDrive/GCRA')
root = base/'verified_dataset/sequences/08'
work = Path(tempfile.mkdtemp(dir='/content'))
repo = work/'repo'
subprocess.run(['git','clone','--depth','1','--branch','fix/temporal-tta-reliability',
                'https://github.com/riccardo-5/GCRA-ConfidencePropagation.git',str(repo)],check=True)
rev = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
scripts = repo/'GCRA/scripts'
reference = repo/'GCRA/reports/kiss08'
manifest = json.loads((reference/'sha256.json').read_text())
local = work/'08'
(local/'velodyne').mkdir(parents=True)
for path, digest in manifest.items():
    if path == 'times.txt' and not (root/path).exists():
        print('No times.txt on Drive. Using chronological frame IDs only.')
        continue
    data = (root/path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Input differs from reference: {path}')
    (local/path).write_bytes(data)
out = base/'pose_audits'/('08_'+rev[:10]+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
print(rev, out, flush=True)
subprocess.run([sys.executable,'-m','pip','install','--target',str(work/'tools'),'uv==0.13.13'],check=True)
uv = str(work/'tools/bin/uv')
env = work/'cpu'
subprocess.run([uv,'venv','--python','3.12',str(env)],check=True)
py = str(env/'bin/python')
subprocess.run([uv,'pip','install','--python',py,'-r',str(reference/'requirements.txt')],check=True)
subprocess.run([py,'-m','unittest','test_validate_kiss'],cwd=scripts,check=True)
subprocess.run([py,'validate_kiss.py',str(local),str(out)],cwd=scripts,check=True)
subprocess.run([py,'vertical.py',str(local),str(out)],cwd=scripts,check=True)
subprocess.run([py,'control.py',str(local),str(out)],cwd=scripts,check=True)
(out/'commit.txt').write_text(rev)
for name in ['validate_kiss.py','vertical.py','control.py','test_validate_kiss.py']:
    shutil.copyfile(scripts/name,out/name)
print('CPU audit saved',out)
