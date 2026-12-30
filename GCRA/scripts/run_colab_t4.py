"""Execute from an explicitly checked out GCRA commit with %run in Colab."""
import json,sys,subprocess,datetime
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
scripts=Path(__file__).resolve().parent
import argparse
import os
import hashlib
import re

parser = argparse.ArgumentParser()
parser.add_argument('--publish-only', metavar='RUN_SHA')
modes = parser.add_mutually_exclusive_group()
modes.add_argument('--ablation08', action='store_true')
modes.add_argument('--fusion08', action='store_true')
modes.add_argument('--fusion10',action='store_true')
modes.add_argument('--compare', choices=['09','10'])
args = parser.parse_args()
if args.ablation08 and args.publish_only is None:
    parser.error('Multi-view ablations are archived; use the original pinned experiment commit.')
# A new unqualified run now means the final sequence-08 protocol.
if args.publish_only is None and not (args.fusion10 or args.compare):
    args.fusion08 = True
args.fusion10 = args.fusion10 or bool(args.compare)
args.fusion08 = args.fusion08 or args.fusion10
child_env = dict(os.environ, GCRA_COMPARE=args.compare or "", GCRA_SEQ10=str(int(args.fusion10)), GCRA_FUSION08=str(int(args.fusion08)), GCRA_ABLATION08='1' if args.ablation08 else '0')
rev = args.publish_only or subprocess.check_output(
    ['git', 'rev-parse', 'HEAD'], cwd=scripts, text=True).strip()
if not re.fullmatch('[0-9a-f]{40}', rev):
    raise ValueError('Expected a full run commit SHA')
out = Path('/content/drive/MyDrive/GCRA/gpu_runs') / rev
if args.ablation08:
    out = out / 'target_gates_v1'
if args.fusion08:
    out = out / 'fusion_v1'
if args.fusion10:
    out = out / ('compare'+args.compare if args.compare else 'seq10')
if args.publish_only is None and not (args.fusion08 and (out/'results.json').exists()
                                    and json.loads((out/'results.json').read_text()).get('complete') is True):
    out.mkdir(exist_ok=True,parents=True)
    log=out/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.log')
    print('GCRA',rev,log,flush=True)
    with log.open('w') as stream:
        proc=subprocess.Popen([sys.executable,'-u',str(scripts/'prepare_t4.py')],
                              env=child_env, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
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

report = json.loads((out / 'results.json').read_text())
manifest = json.loads((out / 'manifest.json').read_text())
if manifest['commit'] != rev or report['complete'] is not True or report['frames'] != 200:
    raise ValueError('Run revision mismatch or incomplete results')


def publish():
    from google.colab import userdata
    import requests

    fields = ['points', 'miou', 'accuracy', 'coverage', 'pseudo_accuracy',
              'mean_confidence', 'ece15', 'iou']
    regions = {'all', 'far', 'transferred', 'transferred_far',
               'common', 'common_far', 'common_pose', 'common_pose_far'}
    if args.ablation08:
        if manifest.get('protocol') != 'target_gates_v1':
            raise ValueError('Unexpected ablation manifest')
        regions.update(('agree', 'disagree'))
    if args.compare:
        if manifest.get('protocol') != 'pose_comparison_v1' or manifest['sequence'] != args.compare:
            raise ValueError('Wrong comparison manifest')
        m = report['metrics']
        methods = ('source','fixed','ratio','geometry')
        backends = ('kitti','kiss_icp')
        if set(m) != {f'{b}_{a}/{s}' for b in backends for a in methods
                      for s in ('all','far','transferred','common')}:
            raise ValueError('Incomplete comparison')
        if m['kitti_source/all'] != m['kiss_icp_source/all']:
            raise ValueError('Source mismatch')
        common = m['kitti_source/common']['points']
        for b in backends:
            matched = m[b+'_source/transferred']['points']
            for a in methods:
                key = b+'_'+a
                if not (0 <= common <= matched <= manifest['support']
                        and m[key+'/all']['points']==manifest['support']
                        and m[key+'/common']['points']==common
                        and m[key+'/transferred']['points']==matched):
                    raise ValueError('Inconsistent population: '+key)
        if args.compare == '10':
            refs = (0.299834,0.299935,0.299924,0.301375)
            if (manifest['support'] != 24077046 or m['kiss_icp_source/transferred']['points'] != 1036037
                    or any(abs(m['kiss_icp_'+a+'/all']['miou']-ref)>1e-5 for a,ref in zip(methods,refs))):
                raise ValueError('Sequence 10 KISS controls differ from the prior run. Results saved on Drive.')
    elif args.fusion08:
        if manifest.get('protocol') != 'fusion_v1':
            raise ValueError('Unexpected fusion manifest')
        expected = {f'{method}/{region}' for method in ('source','fixed','ratio','geometry')
                    for region in ('all','far','transferred')}
        if set(report['metrics']) != expected:
            raise ValueError('Incomplete fusion metrics')
        for method in ('source','fixed','ratio','geometry'):
            row = report['metrics'][method+'/all']
            if args.fusion10:
                matched = report['metrics']['source/transferred']['points']
                if (manifest.get('sequence')!='10' or row['points']!=manifest['support']
                        or not 0<matched<=row['points']
                        or report['metrics'][method+'/transferred']['points']!=matched):
                    raise ValueError('Sequence 10 population mismatch')
            elif row['points'] != 23358158 or report['metrics'][method+'/transferred']['points'] != 1234717:
                raise ValueError('Fusion population differs from target_gates_v1')
            print(method, 'mIoU', row['miou'], 'accuracy', row['accuracy'],
                  'coverage', row['coverage'], 'ECE', row['ece15'])
        for name, ref in [] if args.fusion10 else [('source', 0.41004336383534346), ('fixed', 0.42258195173016533)]:
            if abs(report['metrics'][name+'/all']['miou'] - ref) > 1e-5:
                raise ValueError('Unexpected control mIoU: ' + name)
    rows = {}
    for key, row in sorted(report['metrics'].items()):
        _, region = key.split('/')
        if region not in regions and not region.startswith('before_'):
            continue
        if not re.fullmatch(r'[a-z0-9_.]+/[a-z0-9_.]+', key):
            raise ValueError('Unexpected metric name')
        values = [row.get(field) for field in fields]
        for value in values:
            numbers = value if isinstance(value, list) else [value]
            if any(x is not None and type(x) not in (int, float) for x in numbers):
                raise ValueError('Only numeric metrics can be published')
        rows[key] = values
    if args.ablation08:
        for column in rows.values():
            column[-1] = [round(x, 8) if x is not None else None for x in column[-1]] if column[-1] else None
    if not args.fusion10 and rows['source/all'][0] != 23358158:
        raise ValueError('Unexpected point count')
    payload = json.dumps(dict(columns=fields, rows=rows), separators=(',', ':'), allow_nan=False)
    if args.ablation08:
        print('Target ablations complete', out)
    marker = out / ('published-' + hashlib.sha256(payload.encode()).hexdigest() + '.txt')
    if marker.exists():
        print('Already published', marker.read_text())
        return
    title = 'GCRA target gates v1' if args.ablation08 else 'GCRA Colab'
    if args.fusion08:
        title = 'GCRA fusion v1 · KISS-ICP · single view · confidence only · sigma 0.15 m'
    sequence = '10' if args.fusion10 else '08'
    if args.compare:
        sequence = args.compare
        title = 'GCRA pose comparison v1 · KITTI vs KISS-ICP · frozen fusion · KITTI pairs'
    body = f'### {title} · sequence {sequence} · 200 scans\nCommit: {rev}\n```json\n{payload}\n```'
    if len(body) > 65000:
        raise ValueError('Summary too long')
    failures = []
    for secret in ('GCRA_PR_TOKEN', 'GITHUB_TOKEN'):
        try:
            token = userdata.get(secret).strip()
        except Exception as exc:
            failures.append(f'{secret}: {type(exc).__name__}')
            continue
        if token:
            break
        failures.append(f'{secret}: empty')
    else:
        print('Drive only.', ', '.join(failures))
        print(f"Retry from Colab with --publish-only {rev}" + (' --compare '+args.compare if args.compare else ' --ablation08' if args.ablation08 else ' --fusion10' if args.fusion10 else ' --fusion08' if args.fusion08 else ''))
        return
    response = requests.post(
        'https://api.github.com/repos/riccardo-5/GCRA-ConfidencePropagation/issues/1/comments',
        headers={'Authorization': 'Bearer ' + token}, json={'body': body}, timeout=30)
    if response.status_code != 201:
        raise RuntimeError(f'GitHub HTTP {response.status_code} ({secret}). Results saved on Drive. '
                           f"Rate limit remaining: {response.headers.get('X-RateLimit-Remaining')}. "
                           f"Accepted permissions: {response.headers.get('X-Accepted-GitHub-Permissions')}")
    url = response.json()['html_url']
    marker.write_text(url)
    print('Published', url)


publish()
