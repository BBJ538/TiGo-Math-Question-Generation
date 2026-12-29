"""Secondary checks on saved answers. No re-generation or filtering."""
from run022 import *
from import_v013 import read
def summary(n):
    cnt=Counter();qids={};rect=Counter();mistakes=Counter()
    for t in subset(n):
        if t['count']==1:continue
        rows=[load(file22(n,t,i)) for i in (1,2)]
        x,y=[r['result'] for r in rows]
        if not x['pass_math']:reason='第一题不合格'
        elif not y['pass_math']:reason='仅第二题不合格'
        elif x['key']==y['key']:reason='两题合格但步骤相同'
        else:reason='两题合格且换步骤'
        cnt[reason]+=1
        qids.setdefault(reason,[]).append(t['qid'])
        if rows[0]['response']==rows[1]['response']:cnt['完全照录']+=1
        if not y['pass_math']:mistakes[y['reason']]+=1
        if t['f']==2 and not n.endswith('C'):
            for row in rows:
                p=decode(json.loads(row['response']))
                rect[p['已知量']+p.get('长减去宽的几倍','')]+=1
    return dict(count=cnt,ids=qids,rectangle=rect,second_errors=mistakes)
def signal(a):
    # Derive new/old answer-position frequencies without using the grading function.
    tr=read(paths(a)[0])
    counts=Counter()
    for r in tr:
        if r['task']=='retain':continue
        t=r['contract'];ref=json.loads(r['messages'][2]['content'])
        vs=menu(t['f'],'D',t['order'])
        spec=next(v for v in vs if list(v)==list(ref) and all(x in v[k] for k,x in ref.items()))
        for key,v in spec.items():
            options=v if len(v)>1 else [q[key][0] for q in vs]
            counts[str(len(options))+'选'+str(options.index(ref[key])+1)]+=1
    return counts
def main():
    audit()
    rows={};pos={a:signal(a) for a in 'TG'}
    assert pos['T']==pos['G']
    for a in 'SPTG':
        for n,g,sp in configs(a):
            confirm(D/(n+'.json'))
            r=summary(n);rows[n]=r
            if n.endswith('plain'):print(n,r['count'],r['rectangle'],r['second_errors'])
    put(D/'supplemental.json',dump(dict(metrics=rows,train_positions=pos)))
if __name__=='__main__':main()
