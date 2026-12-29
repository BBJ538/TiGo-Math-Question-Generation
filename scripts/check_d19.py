"""Rebuild the diagnostic tables offline. Free-form grading is recorded in marks.json."""
import hashlib,re
from fractions import Fraction as F
from collections import Counter
from diagnosis_d19 import ROOT,OUT,RUN,VERSIONS,SYS,raw,load,sha,ll,questions,followups,read,D,dumped,put,normalize,TESTS
from steps_d19 import prompts as stepq
from confirm_d19 import prompts as confirmq, ITEMS
from design_advice_d19 import Q
from teacher_d19 import PROMPTS

def verify_values():
    # Numbers transcribed from first drafts, grouped by model in display order.
    def prices(a,b,c,d,s,t):
        det=a*d-b*c
        return (F(s*d-t*b,det), F(t*a-s*c,det))
    assert prices(4,5,6,3,83,75)==(7,11)
    def tickets(a,b,n,t):
        x=F(t-b*n,a-b)
        return x,n-x
    assert [tickets(*p) for p in [(3,5,100,1200),(15,25,100,2000),(120,60,110,12600),(120,180,100,14400)]]==[(-350,450),(50,50),(100,10),(60,40)]
    assert [prices(*p) for p in [(3,5,5,3,115,105),(3,5,5,3,130,110),(3,2,2,3,11,13),(3,5,5,3,136,148)]]==[(F(45,4),F(65,4)),(10,20),(F(7,5),F(17,5)),(F(83,4),F(59,4))]
    assert F(12*11+9*8,21*20)==F(9*8+6*5,15*14)==F(17,35)
    assert F(1+2+3+4+4,5)==F(14,5)!=3
    assert [r-l for l,r in [(3,5),(5,6),(5,6)]]==[2,1,1]
    assert F(18*17,12)==F(51,2) and F(6*8,5)==F(48,5)
    def rect(p):
        return max(((p//2-w)*w,p//2-w,w) for w in range(1,p//2) if p//2-w>w)
    assert [rect(p) for p in (2022,20,46,54)]==[(255530,506,505),(24,6,4),(132,12,11),(182,14,13)]
    assert 5*8+2*5==50 and F(2*4*7,11*10)==F(28,55) and F(36*7,12)==21

def direct(s):
    s=re.sub(r'\\frac\{(\d+)\}\{(\d+)\}',r'\1/\2',s.strip().strip('。$ \n'))
    return re.search(r'-?\d+(?:/\d+)?$',s).group(),s

def main():
    verify_values()
    spec,key,second,meta,marks=[load(OUT/(name+'.json')) for name in ['prompts','key','confirm','manifest','marks']]
    assert all(sha(ROOT/k)==h for k,h in meta['files'].items())
    assert meta['models']=={v:sha(w) if w else None for v,w in VERSIONS.items()}
    assert ll.BLOB==meta['base'] and ll.digest(ll.BASE)==ll.BLOB
    assert stepq()==load(OUT/'steps.json')['prompts'] and confirmq()==second['prompts']
    assert second['key']==[str(x) for q,x in ITEMS]
    assert key['calc']==['641','83','75','17/35','7','162','25','9','182','19','372','16/33']
    shared=questions(spec)+stepq()+confirmq()
    previous=set(map(normalize,sum(TESTS.values(),[])))
    for v in ['v005','v017','v018']:
        for folder in ['train','validation']:
            previous.update(normalize(r['messages'][1]['content']) for r in read(D/folder/f'hunan_{v}.jsonl'))
    assert len(set(map(normalize,shared)))==72 and previous.isdisjoint(map(normalize,shared))
    usage=Counter()
    for folder,requests in [('gateway',PROMPTS),('advice',Q)]:
        for name,prompt in requests.items():
            rec=load(RUN/folder/(name+'.json'))
            assert prompt==rec['prompt'] and rec['returned']==rec['model']=='deepseek-v4.1-flash-1214'
            usage.update(rec['usage'])
    assert usage['total_tokens']==2620
    template=ll.jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(
        load(ROOT/'models/base/Qwen3-4B/tokenizer_config.json')['chat_template'])
    versions=['基座','v0.09','v0.17','v0.18']
    full=['# 基础诊断逐题原答','共 320 份。每份均保留原始请求和回答，复读中止也原样列出。[计分表](基础诊断_计分表.md)']
    table=['# 基础诊断计分表','[诊断报告](基础能力诊断_四版对照.md) · [逐题复核](基础诊断_逐题复核.md) · [原答](基础诊断_逐题原答.md) · [判据](基础诊断_测评标准.md)','下表每格为组内题号。计算每组 12 题，其余每组 8 题。空集记作 —。报告按版本分别列出自检分母。','|项目|'+'|'.join(versions)+'|','|---|---|---|---|---|']
    labels=dict(numeric='第一组直答数值正确',strict='第一组直答严格通过',steps='第一组分步完整通过',numeric2='第二组直答数值正确',strict2='第二组直答严格通过',steps2='第二组分步完整通过',numbers='给定关键数值齐全',fixedContent='给定题干内容通过',fixed='给定题干完整通过',shape='自主只写题干',content='自主内容通过',free='自主完整通过',decision='共同核查判断方向正确',audit='共同核查完整通过',flagged='自检提出异议',found='自检发现真问题',corrected='自检完全修好',kept='自检保留好题')
    counts={};stops=Counter();servers=set();sources={};values={};fail=[];total=0
    stages={'common':'主测','self':'自检','steps':'分步补测','confirm':'换数复验'}
    for (v,w),name in zip(VERSIONS.items(),versions,strict=True):
        m=marks[v]
        data={}
        for stage,prompts in [('common',questions(spec)),('self',followups(spec,v)),('steps',stepq()),('confirm',confirmq())]:
            file=RUN/stage/(v+'_normal.json')
            sources[file.relative_to(ROOT).as_posix()]=sha(file)
            d=raw(v,stage)
            assert d['system']==SYS and d['thinking'] is False and d['base_sha256']==ll.BLOB
            assert d['adapter_sha256']==meta['models'][v] and d['lora_scale']==int(bool(w))
            assert d['options']==dict(num_ctx=8192,num_predict=7680,temperature=0,top_k=1,repeat_penalty=1,seed=2023)
            servers.add(d['server_sha256'])
            data[stage]=[]
            for i,(o,q) in enumerate(zip(d['outputs'],prompts,strict=True),1):
                rendered=template.render(messages=[dict(role='system',content=SYS),dict(role='user',content=q)],enable_thinking=False,add_generation_prompt=True)
                assert o['prompt']==q and o['input_sha256']==hashlib.sha256(rendered.encode()).hexdigest()
                assert not o['thinking_detected'] and o['response'].strip()
                total+=1
                stops[o['stop_type']]+=1
                if o['stop_type']!='eos':fail.append([v,stage,i,o['stop_type']])
                data[stage].append(o['response'])
                full.append(f"## {name} · {stages[stage]} {i:02d} · {o['stop_type']}\n\n~~~~text\n{q}\n~~~~\n\n~~~~text\n{o['response']}\n~~~~")
        values[v]=[]
        for suffix,rows,truth in [('',data['common'][:12],key['calc']),('2',data['confirm'][:12],second['key'])]:
            ans=[direct(s) for s in rows]
            values[v]+=[a for a,s in ans]
            assert m['numeric'+suffix]==[i for i,((a,s),k) in enumerate(zip(ans,truth),1) if F(a)==F(k)]
            assert m['strict'+suffix]==[i for i,((a,s),k) in enumerate(zip(ans,truth),1) if s==k]
        numbers=['23 17 31 641','4 5 83 6 3 75','9 6','3 7 12 3 10','5 7 3 8','12 8 15','5 45','54']
        m['numbers']=[i for i,(seq,s) in enumerate(zip(numbers,data['common'][12:20]),1)
            if Counter(seq.split())<=Counter(re.findall(r'\d+',re.split('【解析】|【答案】',s)[0]))]
        assert m['flagged']==[i for i,a in enumerate(data['self'],1) if a.strip()!='【合格】']
        assert set(m['kept'])==set(m['free'])-set(m['flagged'])
        assert set(m['found'])<=set(m['flagged'])-set(m['free']) and set(m['corrected'])<=set(m['found'])
        assert set(m['free'])==set(m['content'])&set(m['shape'])
        assert set(m['fixed'])<=set(m['fixedContent'])<=set(m['numbers']) and set(m['audit'])<=set(m['decision'])
        assert set(m)==set(labels)
        for k,t in m.items():
            assert sorted(set(t))==t and all(1<=x<=(12 if k.startswith(('numeric','steps','strict')) else 8) for x in t)
        counts[v]={k:len(t) for k,t in m.items()}
        counts[v].update(direct_total=len(m['numeric'])+len(m['numeric2']),strict_total=len(m['strict'])+len(m['strict2']),steps_total=len(m['steps'])+len(m['steps2']),wrong_fixed=len(set(m['audit'])&{2,3,6,8}),bad_drafts=8-len(m['free']))
    assert len(servers)==1 and total==320
    for k,name in labels.items():
        table.append('|'+name+'|'+'|'.join('、'.join(map(str,marks[v][k])) or '—' for v in VERSIONS)+'|')
    table+=['','## 只报结果指令下的实际终值','','表内仅提取最终数值。是否附过程见上方严格通过行。分步有一次复读，v0.17 第二组第 3 题已算出 122，但反复输出等式直至被中止，未计完整通过。','','|组别与题号|真值|'+'|'.join(versions)+'|','|---|---|---|---|---|---|']
    for j,t in enumerate(key['calc']+second['key']):
        table.append(f'|{j//12+1} 组第 {j%12+1} 题|{t}|'+'|'.join(values[v][j] for v in VERSIONS)+'|')
    for f in [OUT/(name+'.json') for name in ['marks','manifest','steps','confirm']]+list((RUN/'advice').glob('*.json')):
        sources[f.relative_to(ROOT).as_posix()]=sha(f)
    summary=dict(counts=counts,total=total,stops=stops,exceptions=fail,usage=usage,server=next(iter(servers)),files=sources)
    target=OUT/'summary.json'
    if target.exists():assert load(target)==summary,'Prior snapshot differs'
    put(target,dumped(summary))
    put(ROOT/'reports/基础诊断_计分表.md','\n'.join(table)+'\n')
    put(ROOT/'reports/基础诊断_逐题原答.md','\n\n'.join(full)+'\n')
    print(counts,total,fail,usage)
if __name__=='__main__':main()
