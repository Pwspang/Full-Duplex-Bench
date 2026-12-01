"""CPU-only imports, model resolution, script parsing, and deterministic input assembly."""
import ast
import json
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoConfig, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from stepaudio2 import Token2wav

root = Path.home() / 'fdb/capacity_runs/duopra'
for script in (Path.home()/'fdb/duopra/scripts').glob('*.py'):
    ast.parse(script.read_text())
paths = sys.argv[1:]
resolved = []
for directory in paths:
    cfg = AutoConfig.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    cls = get_class_from_dynamic_module(cfg.auto_map['AutoModel'], directory, local_files_only=True)
    shards = list(Path(directory).glob('*.safetensors'))
    assert shards, directory
    assert all(x.is_file() for x in shards)
    assert (Path(directory)/'assets/token2wav/flow.pt').is_file()
    resolved.append(dict(path=directory, model_class=str(cls), shards=len(shards)))
audio = []
manifest = []
for clip in sorted((root/'input').glob('clip*.wav')):
    x, _ = librosa.load(clip, sr=16000, mono=True)
    # Short real utterances from separate sessions, separated by 8 seconds.
    x = x[:24*16000]
    manifest.append(dict(path=str(clip), seconds=len(x)/16000))
    audio += [x, np.zeros(8*16000, dtype=np.float32)]
combined = np.concatenate(audio)
combined = np.pad(combined, (0, max(0,120*16000-len(combined))))[:120*16000]
sf.write(root/'input/workload.wav', combined, 16000, subtype='FLOAT')
result = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
              models=resolved, audio=manifest, samples=len(combined), script_parse='passed', imports='passed')
(root/'preflight.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
