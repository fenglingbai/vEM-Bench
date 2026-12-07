#!/usr/bin/env python3
"""Run one Waspsyn fold with only declared inputs in an offline Linux namespace."""
import argparse,json,subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TASK='waspsyn_point_density_calibration_001'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold',choices=[f'train_sample3_vol{i}' for i in range(5)],required=True)
    p.add_argument('--program',type=Path,required=True,help='Standalone Python participant program.')
    p.add_argument('--python-environment',type=Path,required=True,help='Prepared Python virtual environment directory.')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve();program=a.program.resolve(strict=True);env=a.python_environment.resolve(strict=True)
    if out.exists():p.error('Use a new output directory')
    fold=ROOT/'tasks'/TASK/'folds'/a.fold;m=json.loads((fold/'package_manifest.json').read_text())
    if hashlib.sha256((fold/'task.yaml').read_bytes()).hexdigest()!=m['task_card_sha256']:raise ValueError('Task hash mismatch')
    labels=[x for x in m['data_mappings'] if x['data_kind']=='label']
    if len(labels)!=4 or any('/'+a.fold+'/' in x['logical_path'] for x in labels):raise ValueError('Invalid fold label scope')
    for x in m['data_mappings']:
        if not (ROOT/x['canonical_source']).exists():raise FileNotFoundError('Prepare required assets first: '+x['canonical_source'])
    cmd=['bwrap','--die-with-parent','--new-session','--unshare-all','--clearenv']
    for path in ['/usr','/bin','/lib','/lib64']:
        if Path(path).exists():cmd+=['--ro-bind',path,path]
    cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--dir','/work','--ro-bind',str(env),'/venv','--ro-bind',str(program),'/program.py','--ro-bind',str(fold/'task.yaml'),'/work/task.yaml','--ro-bind',str(fold/'protocols'),'/work/protocols']
    for x in m['data_mappings']:cmd+=['--ro-bind',str((ROOT/x['canonical_source']).resolve()),'/work/'+x['logical_path']]
    out.mkdir(parents=True);artifacts=out/'submission';artifacts.mkdir()
    cmd+=['--bind',str(artifacts),'/output','--setenv','HOME','/tmp','--setenv','PATH','/venv/bin:/usr/bin:/bin','--setenv','PYTHONDONTWRITEBYTECODE','1','--chdir','/work','/venv/bin/python','/program.py']
    with (out/'run.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    (out/'execution.json').write_text(json.dumps({'task_id':TASK,'fold':a.fold,'exit_code':r.returncode,'training_label_arrays':4,'network':'isolated','program_sha256':hashlib.sha256(program.read_bytes()).hexdigest()},indent=2)+'\n')
    raise SystemExit(r.returncode)
if __name__=='__main__':main()
