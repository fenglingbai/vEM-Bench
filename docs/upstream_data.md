# Optional source conversion

The benchmark supports both prepared asset downloads and conversion from upstream files. Hosted assets are listed in `data/hosting.json`. `data/upstream_sources.json` records upstream locations and access modes; `data/source_recipes.json` specifies the exact files, array keys, slice order, and transformations required for each supported asset.

## Install conversion dependencies

```bash
python -m pip install -r requirements-data.txt
```

The converter writes only the selected assets and checks their shape, data type, and, where recorded, the SHA-256 of their uncompressed array values. It refuses to overwrite installed assets. Original source files are read-only.

## Direct upstream downloads

For CREMI, obtain the three original files through their registered source keys:

```bash
python scripts/fetch_sources.py --source cremi_A --directory /path/to/upstream --chunk-mib 4
python scripts/fetch_sources.py --source cremi_B --directory /path/to/upstream
python scripts/fetch_sources.py --source cremi_C --directory /path/to/upstream
```

The fetcher verifies each complete file against its recorded SHA-256. Interrupted or invalid downloads are not installed as completed source files. NucMM-Z and the EM30 image archives also have version-pinned source URLs; prepared benchmark downloads avoid fetching the full upstream volumes when available.

## Map files and convert

Create a JSON file containing the source keys required by your selection:

```json
{
  "cremi_A": "/path/to/upstream/sample_A_20160501.hdf",
  "cremi_B": "/path/to/upstream/sample_B_20160501.hdf",
  "cremi_C": "/path/to/upstream/sample_C_20160501.hdf"
}
```

```bash
python scripts/prepare_sources.py --source-map source_map.json --dataset cremi
```

Use `--asset ASSET_ID` to convert a single declared asset. `--output-root` selects an alternative destination; by default, prepared arrays are installed under `data/assets/`. `data/source_map.example.json` shows the keys and expected local source types for all supported datasets. Include only the keys you intend to use.

## Provider-managed access

SyConn supplies the named bird ground-truth archive through its official Google Drive link; `fetch_sources.py --source syconn --directory /path/to/upstream` uses that source. Waspsyn distributes its source archive through the competition's data-access page, which may require a provider account. Obtain the archive under the provider terms and map it to the `syconn` or `waspsyn` source key.

For TIFF collections, map a source key to the directory containing the exact files named in the recipes. For ZIP collections, map it to the original archive. A general dataset homepage does not identify every historical crop package: the registry explicitly distinguishes direct downloads, provider access, and sources whose exact package location has not been established. Local conversion support does not imply that every upstream package is anonymously downloadable.

## Preparation conventions

- SyConn arrays are transposed from XYZ to ZYX after the declared central crop.
- MICrONS label alignment uses the fixed offsets recorded in the asset recipes.
- AC3/AC4 RGB annotations use the source RGB value packed into an unsigned integer.
- Waspsyn point masks are derived using the declared dilation rule; source point tables remain separate assets.
- Hemibrain validity masks preserve the source annotation extent.
- Lucchi++ masks are binary; the robustness input uses the specified intensity transformation.

These are data preparation operations. Task cards remain authoritative for physical calibration, permitted inputs, output labels, and scientific measurements. Create an isolated task input workspace with `prepare_data.py` after installing all assets required by that task.

## Lucchi++

The version-pinned PyTorch Connectomics tutorial archive contains the original-size train/test image arrays and revised Lucchi++ masks in HDF5 format. The four selected benchmark assets, including the derived robustness image, have been compared against this download in every array value.

```bash
python scripts/fetch_sources.py --source lucchi --directory /path/to/upstream
```

Map `lucchi` to the downloaded `lucchi++.zip`, then run `prepare_sources.py` with `--dataset lucchi` and, when required, `--dataset lucchi_robustness`. This optional route obtains the original tutorial archive from its provider; prepared benchmark arrays can be downloaded directly.

For slow CREMI transfers, `--chunk-mib 4` preserves completed byte ranges between retries. The complete source SHA-256 must match before the file is installed.

## AC3/AC4

```bash
python scripts/fetch_sources.py --source ac3ac4 --directory /path/to/upstream --chunk-mib 4
```

Map `ac3ac4` to `AC3AC4Package.zip`, then select `--dataset ac3ac4_kasthuri`. The fetcher supplies the server's public Sectigo intermediate certificate to complete its TLS chain; hostname and certificate verification remain enabled. The certificate is obtained from the issuer's `http://crt.sectigo.com/SectigoPublicServerAuthenticationCAOVR36.crt` endpoint and chains to the system trust store.

## FIB25

The pinned EMNeuron distribution contains all six selected FIB25 arrays. The two 520³ images are in `labeled.rar`; the 250³ images and matching instance annotations are in `valid.rar`. Use the exact `label_0.tif` members below; `label.tif` contains a different annotation representation.

```bash
python scripts/fetch_sources.py --source fib25_labeled --directory /path/to/upstream
python scripts/fetch_sources.py --source fib25_valid --directory /path/to/upstream
7zz x /path/to/upstream/labeled.rar -o/path/to/fib25-labeled 'labeled/Fib-25-fib/0.tif' 'labeled/Fib-25-fib/1.tif'
7zz x /path/to/upstream/valid.rar -o/path/to/fib25-valid 'valid/InDistribution/FIB25-1/raw.tif' 'valid/InDistribution/FIB25-1/label_0.tif' 'valid/InDistribution/FIB25-2/raw.tif' 'valid/InDistribution/FIB25-2/label_0.tif'
```

Install 7-Zip with RAR support for the extraction step (`7zz` on Linux; `7z` on Windows). Map `fib25_labeled` and `fib25_valid` to the two extracted directories, then run `prepare_sources.py --source-map source_map.json --dataset fib25`. The recipe preserves instance IDs while converting labels to the benchmark's integer data type. All six complete arrays have been verified against these downloads. Prepared benchmark arrays can also be downloaded directly; their source terms remain unchanged.
