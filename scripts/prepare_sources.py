#!/usr/bin/env python3
"""Convert exact upstream source files into the assets declared by this distribution."""
import argparse
from contextlib import contextmanager
import io
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np
import zarr
from numcodecs import Blosc

ROOT = Path(__file__).resolve().parents[1]

class Source:
    def __init__(self, path, temporary):
        self.path = Path(path)
        self.temporary = Path(temporary)
        self.archive = zipfile.ZipFile(self.path) if self.path.is_file() and zipfile.is_zipfile(self.path) else None
    def close(self):
        if self.archive: self.archive.close()
    def member_name(self, recipe, field='member'):
        if recipe.get(field): return recipe[field]
        suffix = recipe['member_suffix']
        names = self.archive.namelist() if self.archive else [p.relative_to(self.path).as_posix() for p in self.path.rglob('*') if p.is_file()]
        matches = [n for n in names if n == suffix or n.endswith('/' + suffix)]
        if len(matches) != 1: raise ValueError('Source member is missing or ambiguous: ' + suffix)
        return matches[0]
    def bytes(self, name):
        if self.archive: return self.archive.read(name)
        return (self.path / name).read_bytes()
    @contextmanager
    def file(self, name=None):
        if not name:
            yield self.path
        elif not self.archive:
            yield self.path / name
        else:
            with tempfile.NamedTemporaryFile(dir=self.temporary, suffix=Path(name).suffix) as stream:
                with self.archive.open(name) as member: shutil.copyfileobj(member, stream, length=8 * 1024 * 1024)
                stream.flush()
                yield Path(stream.name)

def transform(data, operation):
    if operation == 'binary': return (data > 0).astype(np.uint8)
    if operation == 'annotation_valid': return (data != np.uint64(2**64 - 3)).astype(np.uint8)
    if operation == 'intensity_shift': return np.round(np.clip(data.astype(np.float64) * 0.75 + 32, 0, 255)).astype(np.uint8)
    return data

def convert(recipe, source, target):
    """Write one array. Source paths are opened read-only."""
    shape = tuple(recipe['shape'])
    array = zarr.open(str(target), mode='w', shape=shape, chunks=tuple(recipe['chunks']), dtype=recipe['dtype'], compressor=Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE))
    kind = recipe['format']
    if kind == 'tiff':
        import tifffile
        with source.file(source.member_name(recipe)) as filename, tifffile.TiffFile(filename) as tf:
            source_shape = tuple(tf.series[0].shape)
            offset = recipe.get('crop_offset_zyx', [0, 0, 0])
            if len(source_shape) != 3 or any(o + n > s for o, n, s in zip(offset, shape, source_shape)):
                raise ValueError('TIFF shape does not cover the declared crop')
            if any(s - n > 1 for s, n in zip(source_shape, shape)):
                raise ValueError('Unexpected TIFF dimensions')
            whole = None if len(tf.pages) == source_shape[0] else tf.asarray()
            for start in range(0, shape[0], 8):
                stop = min(start + 8, shape[0]);z0 = start + offset[0];z1 = stop + offset[0]
                block = tf.asarray(key=range(z0, z1)) if whole is None else whole[z0:z1]
                if block.ndim == 2 and z1 - z0 == 1: block = block[np.newaxis, ...]
                block = block[:, offset[1]:offset[1]+shape[1], offset[2]:offset[2]+shape[2]]
                array[start:stop] = transform(block, recipe.get('operation'))
    elif kind == 'hdf5':
        import h5py
        member = source.member_name(recipe) if recipe.get('member') or recipe.get('member_suffix') else None
        with source.file(member) as filename, h5py.File(filename, 'r') as handle:
            data = handle[recipe['key']]
            for start in range(0, shape[0], 8):
                stop = min(start + 8, shape[0])
                if recipe.get('transpose_xyz'):
                    x, y, z = recipe['crop_offset_xyz']
                    block = data[x:x+shape[2], y:y+shape[1], z+start:z+stop].transpose(2, 1, 0)
                else:
                    if tuple(data.shape) != shape: raise ValueError('HDF5 shape mismatch')
                    block = data[start:stop]
                array[start:stop] = transform(block, recipe.get('operation')).astype(recipe['dtype'], copy=False)
    elif kind == 'png_stack':
        from PIL import Image
        if len(recipe['members']) != shape[0]: raise ValueError('PNG slice count mismatch')
        for z, member in enumerate(recipe['members']):
            with Image.open(io.BytesIO(source.bytes(member))) as image:
                if recipe.get('operation') == 'packed_rgb':
                    rgb = np.asarray(image.convert('RGB'), dtype=np.uint32)
                    plane = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
                else: plane = np.asarray(image.convert('L'))
            if recipe.get('crop_yx'): plane = plane[:recipe['crop_yx'][0], :recipe['crop_yx'][1]]
            plane = transform(plane, recipe.get('operation'))
            if plane.shape != shape[1:]: raise ValueError('PNG dimensions mismatch')
            array[z] = plane
    elif kind == 'waspsyn':
        import h5py
        with source.file(recipe['image_member']) as filename, h5py.File(filename, 'r') as handle:
            if recipe['operation'] == 'raw':
                if tuple(handle['main'].shape) != shape: raise ValueError('Raw shape mismatch')
                for start in range(0, shape[0], 8): array[start:start+8] = handle['main'][start:start+8]
                return
            offset = handle['voxel_offset'][:]
        with source.file(recipe['synapse_member']) as filename, h5py.File(filename, 'r') as handle: points = handle['pre'][:].astype(np.int64)
        if recipe['operation'] == 'points':
            if points.shape != shape: raise ValueError('Point table shape mismatch')
            array[:] = points
        else:
            from scipy.ndimage import binary_dilation
            mask = np.zeros(shape, dtype=bool);local = points - offset
            keep = np.all((local >= 0) & (local < np.asarray(shape)), axis=1)
            if keep.any(): mask[tuple(local[keep].T)] = True
            structure = np.ones((5, 5, 5), dtype=bool);structure[:2, :2, :2] = False
            array[:] = binary_dilation(mask, structure=structure, iterations=1).astype(np.uint8)
    else: raise ValueError('Unsupported source format: ' + kind)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-map', type=Path, required=True, help='JSON mapping source keys to downloaded archives, HDF5 files, or extracted directories.')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--dataset')
    selection.add_argument('--asset', action='append')
    parser.add_argument('--output-root', type=Path, default=ROOT/'data/assets')
    args = parser.parse_args()
    recipes = json.loads((ROOT/'data/source_recipes.json').read_text())['assets']
    allowed = {a['asset_id'] for a in json.loads((ROOT/'data/asset_manifest.json').read_text())['assets']}
    ids = args.asset or [key for key, value in recipes.items() if value['dataset'] == args.dataset]
    if not ids: parser.error('No conversion recipes for this selection')
    mapping = json.loads(args.source_map.read_text())
    for key in ids:
        if key not in recipes or key not in allowed: parser.error('Asset is outside this distribution: ' + key)
        if recipes[key]['source'] not in mapping: parser.error('Missing source key: ' + recipes[key]['source'])
        if not Path(mapping[recipes[key]['source']]).exists(): parser.error('Source does not exist: ' + recipes[key]['source'])
        if (args.output_root/key).exists(): parser.error('Output already exists: ' + key)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for key in ids:
        with tempfile.TemporaryDirectory(prefix='.prepare-', dir=args.output_root) as temporary:
            recipe = recipes[key];source = Source(mapping[recipe['source']], temporary)
            try: convert(recipe, source, Path(temporary)/key)
            finally: source.close()
            if recipe.get('content_sha256'):
                array = zarr.open(str(Path(temporary)/key), mode='r')
                digest = hashlib.sha256()
                for start in range(0, array.shape[0], 8):
                    digest.update(np.asarray(array[start:start+8]).tobytes(order='C'))
                if digest.hexdigest() != recipe['content_sha256']:
                    raise ValueError('Converted content does not match the benchmark asset: ' + key)
            (Path(temporary)/key).rename(args.output_root/key)
        print('Prepared ' + key)

if __name__ == '__main__': main()
