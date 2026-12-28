"""Recover a flushed JSON checkpoint after an interrupted Windows rename."""
from experiment_v018 import RUN,TESTS,load,measure,W,sha
import time
group='cycle18'
path=RUN/group/'v018_normal.json'
tmp=path.with_suffix('.tmp')
if tmp.exists():
    old=load(path);new=load(tmp)
    assert old['adapter_sha256']==new['adapter_sha256']==sha(W)
    assert all(old[k]==new[k] for k in old if k not in ('outputs','session_resource_use'))
    assert old['outputs']==new['outputs'][:-1]
    assert [o['prompt'] for o in new['outputs']]==TESTS[group][:len(new['outputs'])]
    assert new['outputs'][-1]['response'].strip()
    save=path.with_suffix('.checkpoint')
    if not save.exists():save.write_bytes(path.read_bytes())
    assert load(save)==old
    tmp.replace(path)
    print('Recovered',len(new['outputs']),'first outputs',flush=True)
for v in ['v018','v017','v015','v009']:
    dst=RUN/group/(v+'_normal.json')
    if not dst.exists() or len(load(dst)['outputs'])<len(TESTS[group]):measure(v,[group])
