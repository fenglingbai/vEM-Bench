#!/usr/bin/env python3
"""Validate and import prepared assets, or create a task-specific input workspace.

This tool does not download third-party data or grant redistribution rights.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
import zarr
ROOT=Path(__file__).resolve().parents[1]

def verify(path,record):
    if record['kind']=='zarr_array':
        a=zarr.open(str(path),mode='r')
        if list(a.shape)!=record['shape'] or np.dtype(a.dtype)!=np.dtype(record['dtype']):
            raise ValueError('Array shape or dtype mismatch: '+record['asset_id'])
    elif hashlib.sha256(path.read_bytes()).hexdigest()!=record['file_sha256']:
        raise ValueError('File checksum mismatch: '+record['asset_id'])

def install(source,target,copy_files):
    if target.exists() or target.is_symlink():raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    if copy_files:
        shutil.copytree(source,target) if source.is_dir() else shutil.copyfile(source,target)
    else:target.symlink_to(source.resolve(),target_is_directory=source.is_dir())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,help='Prepared data tree matching prepared_source_locator entries.')
    p.add_argument('--asset-map',type=Path,help='Operator JSON mapping asset IDs to prepared source paths.')
    p.add_argument('--check',action='store_true',help='Check installed assets without writing.')
    p.add_argument('--task',help='Create a workspace containing only this task input allowlist.')
    p.add_argument('--fold',help='Fold name for a task with separate fold packages.')
    p.add_argument('--workspace',type=Path)
    p.add_argument('--copy',action='store_true',help='Copy assets instead of creating symlinks.')
    args=p.parse_args();records=json.loads((ROOT/'data/asset_manifest.json').read_text())['assets']
    indexed={r['asset_id']:r for r in records}
    if args.task:
        release=json.loads((ROOT/'release_manifest.json').read_text());allowed={t['task_id'] for t in release['tasks']}
        if args.task not in allowed:p.error('Unknown task in this distribution')
        source=ROOT/'tasks'/args.task
        if args.fold:
            fm=json.loads((source/'package_manifest.json').read_text());folds={f['holdout']:f['package_manifest'] for f in fm.get('folds',[])}
            if args.fold not in folds:p.error('Unknown fold')
            source=(source/folds[args.fold]).parent
        elif (source/'package_manifest.json').exists() and json.loads((source/'package_manifest.json').read_text()).get('folds'):
            p.error('This task requires --fold; do not expose the combined training-label union to a held-out run')
        if not args.workspace or args.workspace.exists():p.error('--workspace must name a new directory')
        manifest=json.loads((source/'package_manifest.json').read_text())
        for m in manifest['data_mappings']:verify(ROOT/m['canonical_source'],indexed[m['canonical_source'].split('/')[-1]])
        args.workspace.mkdir(parents=True)
        shutil.copyfile(source/'task.yaml',args.workspace/'task.yaml')
        shutil.copytree(source/'protocols',args.workspace/'protocols')
        portable={'task_id':args.task,'task_card':'task.yaml','data_mappings':[]}
        for m in manifest['data_mappings']:
            target=args.workspace/m['logical_path']
            if not target.exists():install(ROOT/m['canonical_source'],target,args.copy)
            portable['data_mappings'].append({k:v for k,v in m.items() if k!='canonical_source'})
        (args.workspace/'package_manifest.json').write_text(json.dumps(portable,indent=2)+'\n')
        print('Created task input workspace:',args.workspace)
        return
    supplied=json.loads(args.asset_map.read_text()) if args.asset_map else {}
    missing=[];installed=0
    for record in records:
        target=ROOT/record['path']
        if target.exists():verify(target,record);installed+=1;continue
        if args.check:missing.append(record['asset_id']);continue
        supplied_path=supplied.get(record['asset_id'])
        source=Path(supplied_path).resolve() if supplied_path else args.source_root/record['prepared_source_locator'] if args.source_root else None
        if source is not None and source.exists():
            verify(source,record);install(source,target,args.copy);installed+=1
        elif record.get('preparation',{}).get('operation')=='constant_zero':
            target.parent.mkdir(parents=True,exist_ok=True)
            zarr.open(str(target),mode='w',shape=record['shape'],chunks=record['chunks'],dtype=record['dtype'],fill_value=0);installed+=1
        else:missing.append(record['asset_id'])
    print(json.dumps({'installed_or_verified':installed,'required':len(records),'missing':missing},indent=2))
    raise SystemExit(2 if missing else 0)
if __name__=='__main__':main()
