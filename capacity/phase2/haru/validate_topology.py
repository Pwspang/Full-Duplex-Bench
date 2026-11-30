import itertools,json
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2'
b1=json.loads((root/'haru-b1/server-c16-d0/settings.json').read_text());b3=json.loads((root/'haru-b3/server-c16-d0/settings.json').read_text())
groups={'b12_server_allocation':set(map(tuple,b1['server_physical_keys'])),'b12_client':set(map(tuple,b1['client_physical_keys'])),'b3_server_allocation':set(map(tuple,b3['server_physical_keys'])),'b3_client':set(map(tuple,b3['client_physical_keys']))}
checks={a+' vs '+b:sorted(groups[a]&groups[b]) for a,b in itertools.combinations(groups,2)}
record=dict(physical_cores={k:len(v) for k,v in groups.items()},intersections=checks,all_disjoint=all(not v for v in checks.values()))
(root/'haru-topology-verification.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record));assert record['all_disjoint']
