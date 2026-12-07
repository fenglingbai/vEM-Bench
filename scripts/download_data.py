#!/usr/bin/env python3
"""Download version-pinned benchmark assets and verify archive SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def install_archive(archive, destination, asset_id, expected_sha256):
    """Verify a complete archive before extracting a single declared asset."""
    digest = hashlib.sha256()
    with Path(archive).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError('Archive checksum mismatch: ' + asset_id)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.extract-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            seen = set()
            for entry in bundle.infolist():
                path = PurePosixPath(entry.filename)
                if (not path.parts or path.is_absolute() or '..' in path.parts
                        or '\\' in entry.filename or path.parts[0] != asset_id
                        or stat.S_ISLNK(entry.external_attr >> 16)
                        or entry.filename in seen):
                    raise ValueError('Invalid archive member: ' + entry.filename)
                seen.add(entry.filename)
            if not seen:
                raise ValueError('Empty asset archive')
            bundle.extractall(staging)
        prepared = staging / asset_id
        if not prepared.exists():
            raise ValueError('Archive does not contain its declared asset')
        prepared.rename(destination)

def selected_assets(root, task_id):
    if not task_id:
        return None
    tasks = {t['task_id'] for t in json.loads((root / 'release_manifest.json').read_text())['tasks']}
    if task_id not in tasks:
        raise ValueError('Unknown task in this distribution')
    selected = set()
    for path in (root / 'tasks' / task_id).rglob('package_manifest.json'):
        for mapping in json.loads(path.read_text()).get('data_mappings', []):
            selected.add(mapping['canonical_source'].split('/')[-1])
    def visit(value):
        if isinstance(value, dict):
            for item in value.values(): visit(item)
        elif isinstance(value, list):
            for item in value: visit(item)
        elif isinstance(value, str) and value.startswith('data/assets/'):
            selected.add(value.split('/')[2])
    for config in json.loads((root / 'evaluation/configs/tasks.json').read_text())['tasks']:
        if config['task_id'] == task_id: visit(config)
    return selected

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--task', help='Download inputs and available local references for one task.')
    selection.add_argument('--asset', action='append', help='Download a specific asset; repeat to select several.')
    parser.add_argument('--list', action='store_true', help='Show availability without downloading.')
    args = parser.parse_args()
    delivery = json.loads((ROOT / 'data/hosting.json').read_text())
    allowed = {a['asset_id']: a for a in json.loads((ROOT / 'data/asset_manifest.json').read_text())['assets']}
    selected = set(args.asset) if args.asset else selected_assets(ROOT, args.task)
    if selected is not None and not selected.issubset(allowed):
        parser.error('Selected asset is outside this distribution')
    records = [a for a in delivery['assets'] if selected is None or a['asset_id'] in selected]
    if len({a['asset_id'] for a in records}) != len(records):
        raise ValueError('Duplicate delivery records')
    if {a['asset_id'] for a in records} != (selected if selected is not None else set(allowed)):
        raise ValueError('Delivery manifest does not cover the selected assets')
    if args.list:
        print(json.dumps({'repository': delivery['repository'], 'revision': delivery['revision'], 'assets': records}, indent=2))
        return
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', delivery.get('repository') or ''):
        parser.error('The data repository is not configured in data/hosting.json.')
    if not re.fullmatch(r'[0-9a-f]{40}', delivery.get('revision') or ''):
        parser.error('A fixed Hugging Face commit is required in data/hosting.json.')
    for record in records:
        if (record['asset_id'] not in allowed or record.get('status') != 'available'
                or not re.fullmatch(r'[0-9a-f]{64}', record.get('sha256') or '')):
            parser.error('No hosted download for ' + record['asset_id'] + '; consult docs/upstream_data.md and data/upstream_sources.json.')
        path = PurePosixPath(record['archive_path'])
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid archive path')
        if (ROOT / allowed[record['asset_id']]['path']).exists():
            parser.error('Asset already exists; use prepare_data.py --check to inspect installed data.')
    for record in records:
        url = 'https://huggingface.co/datasets/{}/resolve/{}/{}'.format(
            delivery['repository'], delivery['revision'], urllib.parse.quote(record['archive_path'], safe='/'))
        target = ROOT / allowed[record['asset_id']]['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.download-', dir=target.parent) as temporary:
            archive = Path(temporary) / 'asset.zip'
            # The public download flow requires no token and never sends credentials to redirects.
            with urllib.request.urlopen(url, timeout=120) as response, archive.open('wb') as output:
                shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
            install_archive(archive, target, record['asset_id'], record['sha256'])
        print('Installed ' + record['asset_id'])

if __name__ == '__main__':
    main()
