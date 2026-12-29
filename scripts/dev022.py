"""Pretraining-only rectangle experiment. No access to final scores."""
from core022 import *
LABELS=[['四边之和','长减去宽的差','长边靠墙时另外三边的长度之和','长比两倍宽多的正整数米数','长比三倍宽多的正整数米数'],['周长','长比宽多多少米','一条长边临墙时其余三条边的总米数','长减2倍宽的具体正整数值','长减3倍宽的具体正整数值']]
def dev():
    ts=[]
    for i in range(40):
        single=i<24
        ks=[i%5] if single else [[0,1],[0,3],[0,4],[2,1],[2,3],[2,4],[1,2,4],[0,1,3]][i%8]
        e=(['','菜园','运动场','花圃',''][i//5] if single else '运动场' if i>=32 else '')
        for j in range(2 if single else 1):
            v=j if single else i%2
            clause='或'.join(LABELS[v][x] for x in ks)
            txt=['请做一道初三矩形面积应用题。已知面积，长大于宽，列二次方程求唯一一对正整数长宽。','编写一元二次方程的长方形问题。面积给定，长、宽以米为单位，都是正整数且长大于宽，尺寸要唯一。'][v]
            txt+=('限定为'+e+'。' if e else '')+'除面积与大小限制外，给出'+clause+'。'
            if i>=20 and single:txt=('期中练习。' if not j else '拟一份复习题。')+txt
            ts.append(dict(f=2,id=str(91000+i),order=1100+i,qid='R%02d'%(len(ts)+1),ks=ks,extra=e,text=txt,count=1 if single else 2))
    assert len(set(t['text'] for t in ts))==len(ts)==64
    return ts
def setup():
    ts=dev();valid=0
    for t in ts:
        vs=[list(choices(menu(2,g,t['order']))) for g in 'DF']
        assert set(map(render,vs[0]))=={render(decode(p)) for p in vs[1]} and len(vs[0])==len(vs[1])==30
        types=set()
        for p in vs[1]:
            r=evaluate22(t,'F',p)
            assert r==evaluate22(t,'D',decode(p))
            if r['pass_math']:types.add(r['key']);valid+=1
        assert len(types)>=t['count']
    put(D/'dev.json',dump(ts))
    files=[D/'dev.json',ROOT/'scripts/dev022.py',weight('S'),weight('P'),ROOT/'reports/v0.22训练方案.md',*COMMON]
    put(D/'dev_freeze.json',dump(dict(files=hashes(files),valid=valid,rule='两版权重合并，若展开菜单双设计净增且单题合计最多少2条，或单题净增且双设计不降，采用F。否则保留D。')))
    print('Feasible check',valid)
def outcome():
    confirm(D/'dev_freeze.json')
    out={}
    for a in 'SP':
        for g in 'DF':
            n='dev'+a+g
            confirm(D/(n+'.json'))
            assert load(D/(n+'.json'))['sha']==sha(weight(a))
            vals=[];op=[];wrong=Counter();ct=Counter()
            for t,rows in zip(dev(),verify22(n,g,False,dev()),strict=True):
                if t['count']==1:vals.append(int(rows[0]['result']['pass_math']))
                else:op.append(dual(rows))
                for row in rows:
                    p=decode(json.loads(row['response']));k={'周长':0,'三边和且长边靠墙':2}.get(p['已知量'])
                    if k is None:k={'1':1,'2':3,'3':4}[p['长减去宽的几倍']]
                    part='single' if len(rows)==1 else 'double'
                    ct[part+'_difference']+=int(k not in [0,2])
                    ct[part+'_wrong']+=int(k not in t['ks'])
                    if not row['result']['pass_math']:wrong[row['result']['reason']]+=1
            out[n]=dict(main=sum(vals),dual=list(map(sum,zip(*op))),counts=ct,errors=wrong,items=vals,second=[q[-1] for q in op])
            print(n,sum(vals),out[n]['dual'],ct,flush=True)
    delta=lambda key:sum(key(out['dev'+a+'F'])-key(out['dev'+a+'D']) for a in 'SP')
    m=delta(lambda v:v['main']);k=delta(lambda v:v['dual'][-1])
    chosen='F' if (k>0 and m>=-2) or (m>0 and k>=0) else 'D'
    files=[D/'dev_freeze.json']+[D/(n+'.json') for n in out]
    put(D/'decision.json',dump(dict(files=hashes(files),scores=out,delta=[m,k],chosen=chosen)))
    print('Selected',chosen,m,k)
if __name__=='__main__':
    if len(sys.argv)==1:
        setup()
        for a in 'SP':run22(a,[('dev'+a+g,g,False) for g in 'DF'],dev())
    outcome()
