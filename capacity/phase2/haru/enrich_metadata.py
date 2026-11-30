import csv,json
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2';count=0
for block in ['b1','b2','b3']:
    path=root/f'haru-{block}'/'runs.csv'
    if not path.exists():continue
    with path.open() as stream:entries=list(csv.DictReader(stream))
    for entry in entries:
        dest=Path(entry['run_dir']);file=dest/'run.json'
        if not file.exists():continue
        run=json.loads(file.read_text())
        if 'server_pool' not in run:continue
        pool=Path(run['server_pool']);settings=json.loads((pool/'settings.json').read_text());gpu=json.loads((pool/'gpu_capacity.json').read_text());anchor=json.loads((pool/'server_anchor.json').read_text())
        calibration=json.loads((pool/'contender.ready').read_text())
        run.update(max_sessions=int(settings['env']['MAX_SESSIONS']),mps_pct=int(settings['env']['MPS_PCT']),hostname=anchor['hostname'],gpu_uuid=gpu['uuid'],contender_cpu=settings['contender_cpu'],contender_offered_duty_pct=calibration['offered_duty_pct'],contender_calibration=calibration,serving_snapshot=str(pool/'serving_snapshot'))
        file.write_text(json.dumps(run,indent=2)+'\n');count+=1
print(json.dumps(dict(enriched_runs=count)))
