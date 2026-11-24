"""Download ORCHID training archive from Zenodo (10.5281/zenodo.12636426) on Kelvin2
and unpack directly into data/processed_train/ with 100% SHA-256 verification
against cv_manifests_v1/orchid/fold1.json.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'cv_manifests_v1' / 'orchid' / 'fold1.json'
TARGET = ROOT / 'data' / 'processed_train'
TMP_DIR = ROOT / 'data' / '_zenodo_tmp'
RECORD_API = 'https://zenodo.org/api/records/12636426'


def main():
    payload = json.loads(MANIFEST.read_text(encoding='utf-8'))
    inventory = payload['inventory']
    sha_to_paths = defaultdict(list)
    for rel_path, meta in inventory.items():
        sha_to_paths[meta['sha256']].append(rel_path)
    print(f'Loaded manifest: {len(inventory)} files ({len(sha_to_paths)} unique SHA-256).', flush=True)

    print(f'Querying Zenodo API: {RECORD_API}', flush=True)
    with urllib.request.urlopen(RECORD_API, timeout=60) as resp:
        record = json.loads(resp.read().decode('utf-8'))

    files = record.get('files', [])
    if not files:
        raise RuntimeError('No files found in Zenodo record 12636426.')
    print('Zenodo files:', [(f['key'], round(f['size'] / 1e9, 2)) for f in files], flush=True)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    TARGET.mkdir(parents=True, exist_ok=True)

    matched = set()
    for f in files:
        key = f['key']
        if not key.lower().endswith('.zip'):
            continue
        url = f['links']['self']
        dest = TMP_DIR / key
        if not dest.exists() or dest.stat().st_size != f['size']:
            print(f'Downloading {key} ({f["size"]/1e9:.2f} GB) via curl...', flush=True)
            subprocess.run(['curl', '-L', '-C', '-', '-o', str(dest), url], check=True)
        else:
            print(f'Reusing downloaded {dest}', flush=True)

        print(f'Extracting and SHA-256 matching entries from {key}...', flush=True)
        with zipfile.ZipFile(dest, 'r') as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            for idx, info in enumerate(infos, 1):
                data = zf.read(info)
                digest = hashlib.sha256(data).hexdigest()
                if digest in sha_to_paths:
                    for rel_path in sha_to_paths[digest]:
                        out_path = TARGET / rel_path
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if not out_path.exists():
                            out_path.write_bytes(data)
                        matched.add(rel_path)
                if idx % 1000 == 0 or idx == len(infos):
                    print(f'  scanned {idx}/{len(infos)} entries | matched {len(matched)}/{len(inventory)}', flush=True)

    missing = set(inventory) - matched
    print(f'Matched {len(matched)}/{len(inventory)} manifest files.', flush=True)
    if missing:
        print(f'WARNING: {len(missing)} manifest files missing (first 5): {sorted(missing)[:5]}', file=sys.stderr)
        sys.exit(1)

    print('All 10,228 ORCHID files verified by SHA-256! Cleaning up temporary zip...', flush=True)
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print('SUCCESS: data/processed_train is 100% ready!', flush=True)


if __name__ == '__main__':
    main()
