"""Build the reversible patch from exact pre-instrumentation source copies."""
from pathlib import Path
import difflib
import hashlib
import json
import ast
HERE = Path(__file__).resolve().parent
SRC = Path('/tmp/nemotron-bound-src')
paths = {
 'stage_engine_core_proc.py': 'vllm_omni/engine/stage_engine_core_proc.py',
 'nemotron_voicechat_thinker.py': 'vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py',
 'omni_model_runner.py': 'vllm_omni/worker_v2/omni_model_runner.py',
}
patch = []
manifest = {}
for name, dest in paths.items():
    old = (SRC/name).read_text()
    new = old
    if name == 'stage_engine_core_proc.py':
        new = new.replace('    def step(self):', '    @cap_bound.step_wrapper\n    def step(self):', 1)
    elif name == 'nemotron_voicechat_thinker.py':
        for func, phase in [('preprocess','perception'), ('compute_logits','logits'), ('sample','sampler')]:
            new = new.replace(f'    def {func}(\n' if func != 'compute_logits' else '    def compute_logits(', f'    @cap_bound.timed("{phase}")\n' + (f'    def {func}(\n' if func != 'compute_logits' else '    def compute_logits('), 1)
        new = new.replace('function_tokens = functions.tolist()', 'function_tokens = cap_bound.host_read("functions.tolist", functions.tolist)')
        new = new.replace('int(sampled[row_idx].item())', 'int(cap_bound.host_read("sampled.item", sampled[row_idx].item))')
        new = new.replace('or not bool((encoded_len == 1).all())', 'or not cap_bound.host_read("encoded_len.bool", lambda: bool((encoded_len == 1).all()))')
    else:
        start = new.index('        if batch_desc.cg_mode == CUDAGraphMode.FULL and kstep_frames <= 1:')
        end = new.index('        if kstep_extra and kstep_frames == 0', start)
        new = new[:start] + '        with cap_bound.phase("backbone"):\n' + ''.join('    '+line if line.strip() else line for line in new[start:end].splitlines(True)) + new[end:]
    # Place the import after __future__ if present, otherwise before imports.
    pos = new.index('\n',new.index('from __future__ import annotations'))+1 if 'from __future__ import annotations' in new else new.index('\nimport ')
    new = new[:pos] + '\nfrom vllm_omni import cap_bound\n' + new[pos:]
    ast.parse(new)
    patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+dest,tofile='b/'+dest))
    manifest[dest] = dict(before_sha256=hashlib.sha256(old.encode()).hexdigest(), after_sha256=hashlib.sha256(new.encode()).hexdigest())
new = (HERE/'cap_bound.py').read_text()
patch.extend(difflib.unified_diff([],new.splitlines(True),fromfile='/dev/null',tofile='b/vllm_omni/cap_bound.py'))
(HERE/'prof.patch').write_text(''.join(patch))
(HERE/'patch_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
