"""Unscored separately from the 48 historical items. Never used for optimization."""
from experiment_v015 import MODELS,ll,RUN,OUT,SYS,load,TRAIN,ORIG,VALID,GROUPS
from import_v013 import read,sha
def prompts():
    p=load(OUT/'extra.json')
    assert len(set(p))==len(p)==8 and not set(p)&set(sum(GROUPS.values(),[]))
    for path in (TRAIN,ORIG,VALID):
        assert not set(p)&{r['messages'][1]['content'] for r in read(path)}
    return p
if __name__=='__main__':
    extras=prompts()
    print(sha(OUT/'extra.json'))
    for v in ['v014','v015']:
        ll.ADAPTER=MODELS[v]
        ll.benchmark(True,RUN/'extra',label=v,system=SYS,modes=(False,),custom=extras)
