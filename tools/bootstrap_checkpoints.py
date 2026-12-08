"""Fetch checksummed initialization weights and an optional upstream adapter."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from port_paper_comparison_sources import main as port_sources


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    hash_ = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hash_.update(block)
    return hash_.hexdigest()


def download(entry):
    path = ROOT / entry['path']
    if path.is_file() and digest(path) == entry['sha256']:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.download')
    with urlopen(entry['url'], timeout=60) as response, temporary.open('wb') as output:
        for block in iter(lambda: response.read(1024 * 1024), b''):
            output.write(block)
    if digest(temporary) != entry['sha256']:
        raise RuntimeError(f'Checksum mismatch for {path.name}')
    temporary.replace(path)
    print(path.relative_to(ROOT))


def restore_uwsegformer():
    meta = json.loads((ROOT / 'third_party_sources/uwsegformer.json').read_text(encoding='utf-8'))
    source = ROOT / 'third_party/paper_comparisons/uwsegformer'
    slug = meta['repo'].removeprefix('https://github.com/')
    url = f'https://codeload.github.com/{slug}/zip/{meta["commit"]}'
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != meta['archive_sha256']:
        raise RuntimeError('UWSegFormer archive checksum mismatch')
    needed = ('mmseg/models/backbones/mix_transformer_e.py', 'mmseg/models/decode_heads/segformer_head.py')
    with ZipFile(BytesIO(data)) as archive:
        for filename in needed:
            member, = [name for name in archive.namelist() if name.split('/', 1)[-1] == filename]
            path = source / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))
    port_sources()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uwsegformer', action='store_true')
    options = parser.parse_args()
    entries = json.loads((ROOT / 'checkpoint_sources.json').read_text(encoding='utf-8'))
    for entry in entries:
        download(entry)
    if options.uwsegformer:
        restore_uwsegformer()
