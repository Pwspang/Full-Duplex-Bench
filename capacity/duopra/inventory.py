"""Read checkpoint dtype/shape headers, without loading or converting tensors."""
import collections
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

result = {}
for model_path in map(Path, sys.argv[1:]):
    counts = collections.Counter()
    matrix = collections.Counter()
    for path in model_path.glob('*.safetensors'):
        with path.open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(length))
        for name, tensor in header.items():
            if name == '__metadata__':
                continue
            count = math.prod(tensor['shape'])
            counts[tensor['dtype']] += count
            if name.startswith('llm.model.layers.') and len(tensor['shape']) == 2:
                matrix[tensor['dtype']] += count
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model_path.glob('*.py')}
    result[str(model_path)] = dict(params_by_dtype=dict(counts), thinker_matrix_params_by_dtype=dict(matrix), source_sha256=hashes)
print(json.dumps(result, indent=2))
