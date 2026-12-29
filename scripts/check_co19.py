"""Recheck the frozen inputs, all local calls, program outputs, math and recorded reviews without inference."""
from score_co19 import *
from collections import Counter
from fractions import Fraction as F
from difflib import SequenceMatcher
from co19_math import fields
from teacher_co19 import jobs
from itertools import product
def verify(t,item):
    f=t['f'];k=t['k'];c=item['certificate'];answer=item['answer'];s=item['stem']
    if f==0:
        a,b,v=c['abc'];l,y,r,z=c['ends'];S,h,u=c['peak']
        assert [a<0,a>0,y==z,y!=z,l>0][k]
        assert y==a*l*l+b*l+v and z==a*r*r+b*r+v
        assert F(abs(a)*(r-l)**3,8)==S and h*2==l+r and u==a*h*h+b*h+v
        assert f'P({h},{u})' in answer and f'为{S}，' in answer
    elif f==1:
        m={name:int(v) for name,v in re.findall(r'(AD|AB|DB|DE|BC|AE|EC|面积为)=?([0-9]+)',s)}
        if 'AE' in m:ratio=F(m['AE'],m['AE']+m['EC'])
        elif 'AD' in m:ratio=F(m['AD'],m['AB'] if 'AB' in m else m['AD']+m['DB'])
        else:ratio=F(m['DE'],m['BC'])
        assert 0<ratio<1
        val=[lambda:m['BC']*ratio,lambda:m['DE']/ratio,lambda:m['AB']*ratio,lambda:ratio**2,lambda:m['面积为']*ratio**2][k]()
        assert val==F(c['result']) and answer.endswith(f'为{val}。') and 'DE∥BC' in s
    elif f==2:
        l,w=c['dimensions'];a,b,neg=c['equation']
        assert l*w==-neg and l==a*w+b and l>c['bound']*w and f'{l*w}平方米' in s
        assert [(x,-neg//x) for x in range(1,-neg+1) if neg%x==0 and x>c['bound']*(-neg//x) and x==b+a*(-neg//x)]==[(l,w)]
        assert answer==f'长{l}米，宽{w}米。'
    elif f==3:
        if k<3:
            a,b=c['counts'];n=a+b
            diff=F(2*a*b,n*(n-int(k!=0)))
            assert (diff if k==1 else 1-diff)==F(answer)
        else:
            arr=c['values'];missing=c['missing']
            assert sum(arr)%5==0 and min(arr)>0 and len(arr)==5
            cnt=Counter(arr).most_common()
            if k==4:assert cnt[0][1]>cnt[1][1]
            val=sorted(arr)[2] if k==3 else cnt[0][0]
            assert answer.startswith(f'第五个数为{missing}，') and answer.endswith(f'为{val}。')
    else:
        a,b,v,m,z=c['coeff'];l,r=c['roots']
        assert l<r and [a>0,a<0,m>0,m<0,l*r<0][k]
        assert (b-m)**2-4*a*(v-z)==a*a*(r-l)**2 and b-m==-a*(l+r)
        assert f'({l},{m*l+z})、({r},{m*r+z})' in answer
        assert answer.endswith((f'{l}<x<{r}' if a>0 else f'x<{l}或x>{r}')+'。')
def mask(s):return re.sub(r'[0-9]+','#',norm(s))
def main():
    freeze();retries()
    assert sha(ROOT/'scripts/co19_math.py')==(DATA/'math_sha.txt').read_text()
    assert ll.digest(ll.BASE)==ll.BLOB
    usage=Counter()
    for k,q,b in jobs():
        d=load(OUT/'gateway'/(k+'.json'))
        assert d['prompt']==q and d['returned']==d['model']=='deepseek-v4.1-flash-1214'
        usage.update(d['usage'])
    retry=load(DATA/'retry.json')
    bank=[json.loads(s) for s in (ROOT/'data/v005/bank.jsonl').read_text('utf8').splitlines() if s.strip()]
    train=[json.loads(s) for s in (ROOT/'data/train/hunan_v005.jsonl').read_text('utf8').splitlines() if s.strip()]
    source={r['id']:r['stem'] for r in bank if r['split']=='train'}
    assert len(source)==31 and len(train)==328
    rawtrain=[norm(m['content']) for row in train for m in row['messages'][1:]]
    stats={};outputs=[];snap={};end={};checks=0
    docs=['# v0.19 协同命题逐次记录','[报告](v0.19协同命题对照.md) · [评分](v0.19计分表.md) · [判据](v0.19协同判据.md)','模型首答与一次重试均原样保留。B 组另列程序草稿，C、D 组先列模型字段。被拒绝的组合不会交付成品。']
    tab=['# v0.19 逐题计分表','','[报告](v0.19协同命题对照.md) · [原答](v0.19逐次记录.md) · [判据](v0.19协同判据.md)','','P 完整通过，M 题干成立但推导或答案有误，S 题干无效或不符合要求，T 漏设问或条件，R 题干有效但解答中止，X 方案不满足约束。箭头后是重试。一个失败可能有多个原因，表中列主因。','','|序号|命题要求|A|B|C|D|','|---|---|---|---|---|---|']
    cells={}
    for g in 'ABCD':
        calls=[];first=[];final=[];near=[];stems=[];signatures=[];choices=[];firstchoices=[];same=[];initial_stems=[]
        for t in tasks():
            i=t['id'];key=g+i;codes=[]
            for n in range(1,3 if key in retry else 2):
                fp=path(g,i,n);row=load(fp);snap[fp.relative_to(ROOT).as_posix()]=sha(fp)
                assert row['group']==g and row['attempt']==n and row['id']==i
                q,opt,base=query(t,g)
                if n==2:q+='\n上次未通过，原因是'+retry[key]+'。请重新设计并核查，遵守原要求。'
                assert q==row['prompt'] and row['hash']==hashlib.sha256(mkprompt(q).encode()).hexdigest()
                o=row['output'];s=o['response'];b=row['math']
                assert o['seconds']>0 and o['tokens']>0
                if g=='B':assert b['item']==base['item']
                if opt:
                    p=json.loads(s)
                    assert list(p)==list(opt) and all(v in opt[k] for k,v in p.items())
                    try:item=build(t,g,p)
                    except ValueError as e:assert b['error']==str(e)
                    else:assert item==b['item']
                if b and 'item' in b:
                    verify(t,b['item']);checks+=1
                code,note=grade(t,row)
                if n==1:
                    assert (key in retry)==(code!='P')
                    first.append(code)
                calls.append(row);codes.append(code)
                docs+=['## '+key+' · '+('首答' if n==1 else '重试')+f" · {code} · {o['stop_type']}",'~~~~text\n'+q+'\n~~~~','~~~~text\n'+s+'\n~~~~',note]
                if g=='A':
                    stem=s.split('【解析】')[0].split('【答案】')[0].replace('【题目】','').strip()
                    product=s
                elif b.get('item'):
                    item=b['item']
                    stem=s if g=='B' else item['stem']
                    product=stem+'\n【解析】'+item['solution']+'\n【答案】'+item['answer']
                    docs.append('~~~~text\n'+product+'\n~~~~')
                else:product=stem=''
                if n==1 and code=='P':
                    initial_stems.append(norm(stem))
                    if opt:firstchoices.append((t['f'],s))
                if g=='B' and norm(stem)==norm(item['stem']):same.append(i)
            cells[key]='→'.join(codes)
            final.append(code)
            if code=='P':
                if g=='A':sig=load(DATA/'A_structures.json')[i]
                else:sig=item['structure']
                if opt:choices.append((t['f'],s))
                signatures.append(sig);stems.append(norm(stem))
                scores=[(SequenceMatcher(None,mask(stem),mask(y),autojunk=False).ratio(),k) for k,y in source.items()]
                sim,ref=max(scores)
                near.append((sim,int(i),ref,any(norm(stem) in x for x in rawtrain)))
                outputs.append(dict(key=key,attempt=n,request=t['task'],text=product,stem=stem,structure=sig,nearest=ref,similarity=round(sim,4)))
        end[g]=final
        stats[g]=dict(first=first.count('P'),final=final.count('P'),initial_stem=sum(x in 'PMR' for x in first),stem=sum(x in 'PMR' for x in final),calls=len(calls),pairs=sum(final[j:j+2]==['P','P'] for j in range(0,50,2)),repeat=sum(r['output']['stop_type']=='repetition' for r in calls),tokens=sum(r['output']['tokens'] for r in calls),sec=round(sum(r['output']['seconds'] for r in calls),3),program_sec=round(sum((r['math'] or {}).get('seconds',0) for r in calls),5),copied=len(same),unique_initial=len(set(initial_stems)),unique=len(set(stems)),masked=len(set(map(mask,stems))),structures=len(set(signatures)),structure_counts=Counter(signatures),near=max(near),over80=sum(x[0]>=.8 for x in near),exact=sum(x[-1] for x in near),plans=len(set(choices)),plans_first=len(set(firstchoices)),by_topic=[[v[j:j+10].count('P') for j in range(0,50,10)] for v in (first,final)],fail=Counter(final))
    for t in tasks():tab.append('|'+t['id']+'|'+t['task']+'|'+'|'.join(cells[g+t['id']] for g in 'ABCD')+'|')
    for f in [DATA/x for x in ('A1.txt','A2.txt','B1.json','A_structures.json','manifest.json','retry.json','math_sha.txt')]+[ROOT/'data/v005/bank.jsonl',ROOT/'data/train/hunan_v005.jsonl',ROOT/'scripts/score_co19.py',Path(__file__).resolve()]:
        snap[f.relative_to(ROOT).as_posix()]=sha(f)
    assert len(list((OUT/'runs').glob('*.json')))==sum(s['calls'] for s in stats.values())==200+len(retry)
    assert len(outputs)==sum(s['final'] for s in stats.values())
    result=dict(stats=stats,usage=usage,count=len(outputs),verified=checks,files=snap)
    put(DATA/'results.json',dump(result))
    put(DATA/'passed.jsonl',''.join(json.dumps(o,ensure_ascii=False)+'\n' for o in outputs))
    put(ROOT/'reports/v0.19逐次记录.md','\n\n'.join(docs)+'\n')
    put(ROOT/'reports/v0.19计分表.md','\n'.join(tab)+'\n')
    for g,v in stats.items():print(g,{k:a for k,a in v.items() if k!='structure_counts'})
    print('Total',len(outputs),'verified',checks,usage)
if __name__=='__main__':main()
