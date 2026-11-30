"""Build the optional batch-hook/token-parity patch on top of prof.patch."""
import ast,difflib,hashlib,json,shutil,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
SRC=Path('/tmp/nemotron-bound-src')
TMP=Path('/tmp/nemotron-bound-instrumented')
paths={
 'stage_engine_core_proc.py':'vllm_omni/engine/stage_engine_core_proc.py',
 'nemotron_voicechat_thinker.py':'vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py',
 'omni_model_runner.py':'vllm_omni/worker_v2/omni_model_runner.py',
 'omni_model_state.py':'vllm_omni/worker_v2/model_states/omni_model_state.py',
}
TMP.mkdir(exist_ok=True)
for name,path in paths.items():
 dest=TMP/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(SRC/name,dest)
(TMP/'vllm_omni/cap_bound.py').unlink(missing_ok=True)
subprocess.run(['patch','-d',str(TMP),'-p1','-i',str(HERE/'prof.patch')],check=True)
changes={}
p='vllm_omni/worker_v2/model_states/omni_model_state.py';old=(TMP/p).read_text()
new=old.replace('import inspect\n','import inspect\nimport os\nfrom vllm_omni import cap_bound\n',1)
needle='        for i, req_idx, start, n_tok, info, _is_prefill in preprocess_entries:\n'
assert new.count(needle)==1
block='''        # Counterfactual: restore the legacy perception batch preparation.
        # Scalar fusion still runs; source_input_seq makes perception idempotent.
        cap_bound.compare_model(self.model, len(preprocess_entries))
        if cap_bound.BATCH_PERCEPTION and os.getenv("CAP_STAGE_ID") == "0":
            cap_entries = [entry for entry in preprocess_entries if entry[3] == 1 and entry[0] not in batched_indices]
            if cap_entries:
                if not callable(getattr(self.model, "preprocess_batch", None)):
                    raise RuntimeError(f"CAP_BATCH_PERCEPTION has no public hook: {type(self.model).__name__}")
                cap_ids = [str(entry[4]["req_id"]) for entry in cap_entries]
                cap_bound.compare_batch(cap_ids, [bool(entry[5]) for entry in cap_entries])
                with cap_bound.phase("perception_batch"):
                    self.model.preprocess_batch(
                        req_ids=cap_ids,
                        model_intermediate_buffer={str(entry[4]["req_id"]): entry[4] for entry in cap_entries},
                        device=embeds.device,
                    )

'''
new=new.replace(needle,block+needle);changes[p]=(old,new)
p='vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py';old=(TMP/p).read_text()
needle='            self._duplex_previous_text_tokens[request_id] = int(cap_bound.host_read("sampled.item", sampled[row_idx].item))\n'
assert old.count(needle)==1
new=old.replace(needle,needle+'            cap_bound.compare_token(request_id, session, self._duplex_previous_text_tokens[request_id])\n')
new=new.replace('    def _duplex_stable_frames(\n', '    @cap_bound.watch_frames\n    def _duplex_stable_frames(\n',1)
changes[p]=(old,new)
p='vllm_omni/engine/stage_engine_core_proc.py';old=(TMP/p).read_text()
new=old.replace('    @cap_bound.step_wrapper\n', '    @cap_bound.compare_step_wrapper\n    @cap_bound.step_wrapper\n',1)
changes[p]=(old,new)
p='vllm_omni/cap_bound.py';old=(TMP/p).read_text()
new=old+'''

# Counterfactual parity capture reads CPU integers already committed by sample.
COMPARE_ROOT = os.getenv('CAP_COMPARE_DIR')
BATCH_PERCEPTION = os.getenv('CAP_BATCH_PERCEPTION') == '1'
COMPARE_STEP = None
COMPARE_INDEX = 0
MODEL_NOTED = False

def _compare_emit(record):
    if not COMPARE_ROOT:
        return
    path = Path(COMPARE_ROOT)
    path.mkdir(parents=True, exist_ok=True)
    record['t_ns'] = time.monotonic_ns()
    record['step'] = COMPARE_INDEX
    record['batch_flag_cached'] = BATCH_PERCEPTION
    record['batch_flag_runtime'] = os.getenv('CAP_BATCH_PERCEPTION')
    with (path / f'compare-{os.getpid()}.jsonl').open('a') as f:
        f.write(json.dumps(record, separators=(',', ':')) + '\\n')

def compare_token(request_id, session, token):
    if COMPARE_STEP is not None:
        COMPARE_STEP['token_rows'].append(request_id)
    if COMPARE_ROOT:
        _compare_emit(dict(kind='token', request_id=request_id, source_input_seq=session.get('last_input_seq'), token=token))

def compare_batch(req_ids, prefill_flags):
    if COMPARE_STEP is not None:
        COMPARE_STEP['batch_calls'].append(dict(entries=len(req_ids), req_ids=req_ids, prefill_flags=prefill_flags))
    if COMPARE_ROOT:
        _compare_emit(dict(kind='batch', rows=len(req_ids), req_ids=req_ids, prefill_flags=prefill_flags))
'''

new += r"""

def compare_model(model, rows):
    global MODEL_NOTED
    if COMPARE_ROOT and not MODEL_NOTED and os.getenv('CAP_STAGE_ID') == '0':
        MODEL_NOTED = True
        import sys
        mod = sys.modules.get('vllm_omni.worker_v2.model_states.omni_model_state')
        _compare_emit(dict(kind='model', model_type=type(model).__name__, rows=rows,
            private_hook=hasattr(model, '_duplex_stable_frames'), public_hook=callable(getattr(model,'preprocess_batch',None)),
            model_state_file=getattr(mod,'__file__',None)))

def watch_frames(fn):
    if not COMPARE_ROOT:
        return fn
    @functools.wraps(fn)
    def wrapped(self, entries, device):
        if COMPARE_STEP is not None:
            new_count = sum(int(d['source_input_seq']) != sess.get('last_input_seq') for sess,d in entries)
            COMPARE_STEP['frame_calls'].append(dict(entries=len(entries), new_entries=new_count))
        return fn(self, entries, device)
    return wrapped

def compare_step_wrapper(fn):
    if not COMPARE_ROOT:
        return fn
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global COMPARE_STEP, COMPARE_INDEX
        if os.getenv('CAP_STAGE_ID') != '0':
            return fn(*args, **kwargs)
        COMPARE_INDEX += 1
        COMPARE_STEP = dict(kind='step_audit', batch_calls=[], frame_calls=[], token_rows=[])
        try:
            return fn(*args, **kwargs)
        finally:
            data = COMPARE_STEP
            COMPARE_STEP = None
            if data['frame_calls'] or data['batch_calls'] or data['token_rows']:
                _compare_emit(data)
    return wrapped
"""
changes[p]=(old,new)
patch=[];manifest={}
for path,(old,new) in changes.items():
 ast.parse(new)
 patch.extend(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
 manifest[path]=dict(before_sha256=hashlib.sha256(old.encode()).hexdigest(),after_sha256=hashlib.sha256(new.encode()).hexdigest())
(HERE/'counterfactual.patch').write_text(''.join(patch))
(HERE/'counterfactual_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
