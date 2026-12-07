#!/usr/bin/env python3
"""Fetch a registered upstream file and verify its exact SHA-256."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import ssl
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def tls_context(record):
    context = ssl.create_default_context()
    if record.get('tls_intermediate'):
        context.load_verify_locations(cafile=str(ROOT / record['tls_intermediate']))
    return context


def ranged_download(record, directory, chunk_bytes, workers=4):
    """Resume verified-size HTTP ranges; validate the complete file before install."""
    total = record.get('bytes')
    if not isinstance(total, int) or total <= 0:
        raise ValueError('Ranged downloads require a registered source size')
    parts = directory / ('.parts-' + record['sha256'])
    parts.mkdir(exist_ok=True)

    def fetch(start):
        stop = min(total, start + chunk_bytes) - 1
        path = parts / str(start)
        if path.exists() and path.stat().st_size == stop - start + 1:
            return path
        for attempt in range(5):
            try:
                request = urllib.request.Request(record['download_url'], headers={'Range': f'bytes={start}-{stop}'})
                with urllib.request.urlopen(request, timeout=60, context=tls_context(record)) as response:
                    expected = f'bytes {start}-{stop}/{total}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Provider did not return the requested byte range')
                    block = response.read()
                if len(block) != stop - start + 1:
                    raise ValueError('Incomplete byte range')
                path.write_bytes(block)
                return path
            except (OSError, ValueError) as error:
                print(f'Retrying source range {start}-{stop}: {error}', flush=True)
                if attempt == 4:
                    raise
                time.sleep(2)

    starts = range(0, total, chunk_bytes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(fetch, starts), 1):
            if index == 1 or index % 16 == 0:
                print(f'Downloaded {min(index * chunk_bytes, total)} / {total} bytes', flush=True)
    target = directory / record['filename']
    with tempfile.TemporaryDirectory(prefix='.source-', dir=directory) as temporary:
        partial = Path(temporary) / 'download'
        with partial.open('wb') as output:
            for start in starts:
                output.write((parts / str(start)).read_bytes())
        if digest(partial) != record['sha256']:
            raise ValueError('Source checksum mismatch; remove the .parts directory before retrying')
        partial.rename(target)
    for start in starts:
        (parts / str(start)).unlink()
    parts.rmdir()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4, help='Concurrent range requests (1–8; default: 4).')
    parser.add_argument('--chunk-mib', type=int, help='Resume an HTTP range download in chunks of this size (1–64 MiB).')
    args = parser.parse_args()
    sources = json.loads((ROOT / 'data/upstream_sources.json').read_text())['sources']
    if args.source not in sources:
        parser.error('Unknown source key')
    record = sources[args.source]
    if not record['download_url']:
        parser.error('Obtain the specified package from ' + record['provider_url'] + ' and configure source_map.example.json.')
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    if args.chunk_mib is not None and not 1 <= args.chunk_mib <= 64:
        parser.error('--chunk-mib must be between 1 and 64')
    args.directory.mkdir(parents=True, exist_ok=True)
    target = args.directory / record['filename']
    if target.exists():
        if digest(target) != record['sha256']:
            parser.error('Existing file has the wrong checksum')
    elif args.chunk_mib:
        target = ranged_download(record, args.directory, args.chunk_mib * 1024 * 1024, args.workers)
    else:
        with tempfile.TemporaryDirectory(prefix='.source-', dir=args.directory) as temporary:
            partial = Path(temporary) / 'download'
            with urllib.request.urlopen(record['download_url'], timeout=120, context=tls_context(record)) as response, partial.open('wb') as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
            if digest(partial) != record['sha256']:
                raise ValueError('Downloaded file checksum mismatch')
            partial.rename(target)
    print(json.dumps({'source': args.source, 'file': str(target), 'bytes': target.stat().st_size, 'sha256': record['sha256']}))


if __name__ == '__main__':
    main()
