"""Complete F-only anchor serialization. All D, C, tasks, labels and scores stay frozen."""
import eval022 as ev
from eval022 import *
from session022 import stage,train
original=ev.subset
def subset(n):
    ts=original(n)
    if n.endswith('alt'):
        for t in ts:
            if t['count']!=3:continue
            p=t['anchor']['D']
            equal=[q for q in choices(menu(2,'F',t['order'])) if decode(q)==p]
            assert len(equal)==1 and evaluate22(t,'F',equal[0])==evaluate22(t,'D',p)
            t['anchor']['F']=equal[0]
    return ts
ev.subset=subset
def audit():
    files=[ROOT/'scripts/run022.py',D/'freeze.json']
    encoded={t['qid']:t['anchor'] for t in subset('Salt') if t['count']==3}
    assert len(encoded)==6
    put(D/'extra_anchors.json',dump(dict(files=hashes(files),anchors=encoded)))
if __name__=='__main__':
    audit()
    if sys.argv[1]=='before':
        for a in 'SP':runarm(a)
    elif sys.argv[1]=='arm':runarm(sys.argv[2])
    elif sys.argv[1]=='all':
        train()
        for a in 'TG':
            if not (D/(a+'alt_scores.json')).exists():stage('run022','arm',a)
        for a in 'TGSP':
            if a in 'TG':stage('eval022','history',a)
            stage('eval022','free',a)
