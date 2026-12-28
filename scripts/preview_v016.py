"""Publish unaltered generated text plus reviewed pass counts for v0.16."""
from check_v016 import ROOT,D,OUT,REF,RUN,TESTS,MODELS,GROUPS,load,read,paired,versions
from tally_v014 import OLD
from collections import Counter
import sys
R=ROOT/'reports'
LABELS=dict(stem16='v0.16 题干专项',probes='固定回归',transfer='迁移',fresh='v0.13 自主命题',new='v0.14 新测',extra='v0.15 补充测试')
def tag(v):return 'v0.'+v[-2:]
def write(title,parts):
    p=R/('v0.16'+title+'.md')
    p.write_text('\n\n'.join(parts)+'\n',encoding='utf8')
    print(p)
def report():
    raw=['# v0.16 同题原答','按组独立编号。主测试 48 项共 288 份回答。旧补测和本轮题干专项各 24 份。以下保留模型原答，包括错误和重复中止，模型自称的来源未经证实。[逐题复核](v0.16逐题复核.md) · [计分](v0.16计分表.md)']
    score=['# v0.16 逐项计分','✓ 表示逐题复核通过，× 表示未通过。专项同时列出格式通过和整题通过数。[判据](v0.16测评标准.md) · [分析](v0.16试训与对照.md)']
    marks={**OLD,**{v:load(D/v/'passed.json') for v in ['v014','v015','v016']}}
    other={**load(D/'v015/extra_passed.json'),'v016':load(OUT/'extra_passed.json')}
    stems=load(OUT/'stem_passed.json')
    stops=Counter()
    for g,desc in LABELS.items():
        ds=paired(g)
        vs=versions(g)
        ids={v:(other[v] if g=='extra' else stems[v]['full'] if g=='stem16' else marks[v][g]) for v in vs}
        for v in vs:
            rows=ds[v]['outputs']
            if g in GROUPS:stops[v]+=sum(not r['stopped'] for r in rows)
            assert ids[v]==sorted(set(ids[v])) and all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in ids[v])
            if g=='stem16':
                form=stems[v]['format']
                assert set(ids[v])<=set(form) and sorted(set(form))==form
                assert all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in form)
                print(v,'stem only format',len(form),'full',len(ids[v]))
        header='## '+desc
        raw+=[header]
        lines=['|序号|'+'|'.join(tag(v) for v in vs)+'|','|---:|'+':---:|'*len(vs)]
        for i,prompt in enumerate(TESTS[g],1):
            raw += [f'### {g} · {i}','~~~~text\n'+prompt+'\n~~~~']
            lines+=['|'+str(i)+'|'+'|'.join('✓' if i in ids[v] else ('仅格式' if g=='stem16' and i in stems[v]['format'] else '×') for v in vs)+'|']
            for v,d in ds.items():
                x=d['outputs'][i-1]
                raw+=[f"**{tag(v)}**　{x['stop_type']} · {x['seconds']:.2f} 秒",'~~~~text\n'+x['response']+'\n~~~~']
        lines+=['|通过|'+'|'.join(f'{len(ids[v])}/{len(TESTS[g])}' for v in vs)+'|']
        score+=[header,'\n'.join(lines)]
        prev,new=set(ids['v015']),set(ids['v016'])
        print(g,'gains',sorted(new-prev),'losses',sorted(prev-new))
    for v,m in marks.items():
        assert set(m)==set(GROUPS)
        print(v,{k:len(m[k]) for k in GROUPS},'sum',sum(map(len,m.values())),'stopped early',stops[v])
        print('audit/compose/repair/reverse/solve/stem',[sum((i-1)%6==j for i in m['probes']) for j in range(6)])
    write('逐题原答',raw)
    write('计分表',score)
if __name__=='__main__':report()
