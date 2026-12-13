"""Execute from an explicitly checked out GCRA commit with %run in Colab."""
import json,sys,subprocess,datetime
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
scripts=Path(__file__).resolve().parent
rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=scripts,text=True).strip()
out=Path('/content/drive/MyDrive/GCRA/gpu_runs')/rev
out.mkdir(exist_ok=True,parents=True)
log=out/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.log')
print('GCRA',rev,log,flush=True)
with log.open('w') as stream:
    proc=subprocess.Popen([sys.executable,'-u',str(scripts/'prepare_t4.py')],
                          stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
    try:
        for line in proc.stdout:
            print(line,end='',flush=True)
            stream.write(line)
            stream.flush()
    finally:
        if proc.poll() is None and sys.exc_info()[0] is not None:
            proc.terminate()
    rc=proc.wait()
if rc:
    raise RuntimeError(f'GCRA stopped (exit {rc}). Log: {log}')
report=json.loads((out/'results.json').read_text())
assert report['complete'] and report['frames']==200
# Optional access explicitly enabled by granting this notebook the named secret.
def publish():
    from google.colab import userdata
    import requests
    try:
        token=userdata.get('GCRA_PR_TOKEN')
    except Exception:
        print('No GCRA_PR_TOKEN. Results remain on Drive.')
        return
    if not token:
        return
    rows={key:val for key,val in report['metrics'].items()
          if key.split('/')[-1] in ('all','far','transferred','common_pose','common_pose_far')}
    body='### GCRA Colab · 200 scans · sequence 08\nCommit: '+rev+'\n```json\n'+json.dumps(rows)+'\n```'
    if len(body)>65000:
        raise ValueError('Summary too long')
    if not (out/'published.txt').exists():
        response=requests.post('https://api.github.com/repos/riccardo-5/GCRA-ConfidencePropagation/issues/1/comments',
                headers={'Authorization':'Bearer '+token},json={'body':body},timeout=30)
        response.raise_for_status()
        (out/'published.txt').write_text(response.json()['html_url'])
        print('Published',response.json()['html_url'])
publish()
