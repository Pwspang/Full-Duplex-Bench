#!/usr/bin/env python3
"""Portable int16, model-period frame cache; no source recordings are copied."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile


def prepare(path, rate, width=None):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.astype(np.float64).mean(axis=1)
    elif np.issubdtype(data.dtype, np.integer):
        bits = np.iinfo(data.dtype).bits
        data = (data.astype(np.float64) - (128 if bits == 8 else 0)) / (2 ** (bits - 1))
    else:
        data = data.astype(np.float64)
    # Multichannel integer data needs its original dtype's scale.
    original = wavfile.read(path, mmap=True)[1]
    if original.ndim > 1 and np.issubdtype(original.dtype, np.integer):
        bits = np.iinfo(original.dtype).bits
        data = (data - (128 if bits == 8 else 0)) / (2 ** (bits - 1))
    if sr != rate:
        g = math.gcd(sr, rate)
        data = resample_poly(data, rate // g, sr // g)
    width = width or rate * 80 // 1000
    pcm = np.clip(np.rint(data * 32768), -32768, 32767).astype('<i2')
    pcm = np.pad(pcm, (0, (-len(pcm)) % width)).reshape(-1, width)
    return pcm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--data-root', default='/home/ws/fdb_data')
    p.add_argument('--rate', type=int, help='Default 16000 Nemotron; 24000 Haru')
    p.add_argument('--frame-samples', type=int, help='Samples per input frame (default 1280 Nemotron; 3200 Haru)')
    p.add_argument('--model', default='nemotron')
    p.add_argument('--limit', type=int, default=0, help='Max files per content class; 0 means all')
    a = p.parse_args()
    a.rate = a.rate or (24000 if a.model == 'haru' else 16000)
    width = a.frame_samples or (3200 if a.model == 'haru' else round(a.rate * .08))
    if a.rate <= 0 or width <= 0:
        p.error('rate and frame samples must be positive')
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    root = Path(a.data_root)
    manifest = {'model': a.model, 'sample_rate': a.rate, 'frame_ms': width / a.rate * 1000, 'frame_samples': width, 'dtype': 'int16', 'files': []}
    for kind, pattern in [('busy', 'runs/long_session/inputs/long_busy_*/input.wav'),
                          ('mostly_silent', 'runs/long_session/inputs/long_mostly_silent_*/input.wav'),
                          ('fdb_clips', 'extracted/fdb_v3_data_released/*/input.wav')]:
        paths = [x for x in sorted(root.glob(pattern)) if '.DS_Store' not in x.parts]
        if a.limit:
            paths = paths[:a.limit]
        for path in paths:
            name = kind + '_' + hashlib.sha256(str(path).encode()).hexdigest()[:12] + '.npy'
            data = prepare(path, a.rate, width)
            np.save(out / name, data, allow_pickle=False)
            manifest['files'].append({'kind': kind, 'path': name, 'source': str(path), 'frames': len(data),
                                      'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            print(kind, path.parent.name, data.shape, flush=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not manifest['files']:
        sys.exit('No audio found')

if __name__ == '__main__':
    main()
