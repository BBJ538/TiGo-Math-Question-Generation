"""Offline pre/post check. Distinguishes open second designs from retries."""
from eval020 import *
from pathlib import Path
from collections import Counter
from math import comb
PRE=['C09','old09','D09']
POST=['D20','old20','C20']
def summarize(n):
    mode,w=routes[n]
    receipt=RUN/n/'adapter.txt'
    assert sha(w)==receipt.read_text()
    files=[receipt];details=[];sigs=[];stems=[];tokens=0;seconds=0
    for t in questions():
        prev='';scores=[]
        for j in range(1,3 if t['qid'][0]=='O' else 2):
            path=rawfile(n,t,j);files.append(path)
            row=load(path)
            q,vs=requests_for(t,mode,prev)
            assert hashlib.sha256(q.encode()).hexdigest()==row['input_sha']
            assert row['stop'] in ['eos','word']
            prev=row['response']
            p=json.loads(prev)
            assert any(list(v)==list(p) and all(x in v[k] for k,x in p.items()) for v in vs)
            res=assess(t,mode,p)
            assert res==row['result']
            scores.append(res)
            seconds+=row['seconds'];tokens+=row['tokens']
        ok=all(v['pass_math'] for v in scores)
        reason='、'.join(v['reason'] for v in scores if not v['pass_math'])
        if ok and len(scores)==2 and scores[0]['sig']==scores[1]['sig']:ok=False;reason='重复关系'
        if ok and len(scores)==1:
            stems.append(scores[0]['item']['stem']);sigs.append((t['f'],str(scores[0]['sig'])))
        details.append(dict(q=t['qid'],ok=ok,reason=reason))
    tab=[d['ok'] for d in details]
    summary=dict(main=sum(tab[:100]),paired=sum(a and b for a,b in zip(tab[:100:2],tab[1:100:2])),
                 hold=sum(a for a,t in zip(tab,questions()) if t['hold']),open=sum(tab[100:]),
                 by=[sum(tab[i:i+20]) for i in range(0,100,20)],open_by=[sum(tab[i:i+4]) for i in range(100,120,4)],
                 tokens=tokens,seconds=round(seconds,2),unique=len(set(stems)),types=len(set(sigs)),
                 open_repeat=sum(d['reason']=='重复关系' for d in details[100:]),errors=Counter(d['reason'] for d in details[:100] if not d['ok']))
    return summary,details,files
def paired(a,b):
    gains=[y['q'] for x,y in zip(a,b) if y['ok'] and not x['ok']]
    losses=[y['q'] for x,y in zip(a,b) if not y['ok'] and x['ok']]
    # Treat paired paraphrases as a single cluster.
    groups=[sum(int(y['ok'])-int(x['ok']) for x,y in zip(a[j:j+2],b[j:j+2])) for j in range(0,100,2)]
    plus=sum(v>0 for v in groups);minus=sum(v<0 for v in groups)
    m=plus+minus
    p=min(1,2*sum(comb(m,k) for k in range(min(plus,minus)+1))/(2**m))
    return dict(gain=gains,loss=losses,up=plus,down=minus,sign_p=round(p,6))
def score(post):
    freeze()
    paths=[D/'freeze.json',D/'manifest.json',D/'tokens.json',Path(__file__).resolve()]
    stats={};details={};deltas={}
    for n in PRE+(POST if post else []):
        stats[n],details[n],fs=summarize(n)
        paths.extend(fs)
        print(n,stats[n],flush=True)
    assert stats['D09']['main']<=95,'ceiling'
    for x,y in [('old09','D09')]+([('D09','D20'),('old09','old20'),('old20','D20'),('C09','C20'),('C20','D20')] if post else []):
        deltas[x+'-'+y]=paired(details[x][:100],details[y][:100])
    for x,y in [('old09','D09')]+([('old20','D20')] if post else []):
        for t in questions():
            if t['f'] not in (2,3):
                assert load(rawfile(x,t,1))['input_sha']==load(rawfile(y,t,1))['input_sha']
    report=dict(stats=stats,details=details,changes=deltas,files={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    if post:
        pre=load(D/'before.json')
        assert all(sha(ROOT/f)==h for f,h in pre['files'].items())
        assert all(details[r]==pre['details'][r] for r in PRE)
    put(D/('after.json' if post else 'before.json'),dump(report))
    return report
if __name__=='__main__':score(sys.argv[1]=='after')
