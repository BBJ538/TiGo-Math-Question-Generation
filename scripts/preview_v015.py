"""Generate side-by-side evidence and count manually reviewed results."""
from check_v015 import MODELS,ROOT,D,OUT,TRAIN,ORIG,load,read,records,matched,GROUPS,prompts,control
from tally_v014 import OLD
from collections import Counter
import sys
R=ROOT/'reports'
LABELS=dict(new='v0.14 新测',fresh='v0.13 自主命题',transfer='迁移',probes='固定回归',extra='顺序不限的补充测试')
def emit(name,parts):
    p=R/('v0.15'+name+'.md')
    p.write_text('\n\n'.join(parts)+'\n',encoding='utf8')
    print(p)
def examples():
    control()
    a,b=read(ORIG),read(TRAIN)
    lines=['# v0.15 样本对照','两版都从同一份 368 条任务出发，所有输入完全相同。本页展示 3 条调整和 1 条遵守指定顺序的原样保留样本。下列内容属于训练材料。[160 条变更清单](../data/v015/changed.jsonl) · [核验脚本](../scripts/check_v015.py)']
    for k in ['v14-buy-1-compose','v14-arc-1-reverse','v14-bags-1-solve','f4-a-compose']:
        x,y=next((x,y) for x,y in zip(a,b) if x['id']==k)
        lines+=['## '+k,'**两版训练要求**','~~~~text\n'+x['messages'][1]['content']+'\n~~~~']
        if x==y:lines+=['**两版相同，保留指定顺序**','~~~~text\n'+x['messages'][-1]['content']+'\n~~~~']
        else:
            for tag,row in [('v0.14',x),('v0.15',y)]:
                lines+=['**'+tag+'**','~~~~text\n'+row['messages'][-1]['content']+'\n~~~~']
    emit('样本对照',lines)
def version(v):return 'v0.'+v[-2:]
def outputs():
    raw=['# v0.15 五版逐题原答','每组题目从 1 开始编号。48 项主测试共 240 份原答，另 8 项补充测试只比较 v0.14 与 v0.15，共 16 份。每份均为单次原始输出。模型附加的来源、年份、难度等未经证实。[规则](v0.15测评标准.md) · [计分](v0.15计分表.md)']
    table=['# v0.15 五版逐项计分','按[事前判据](v0.15测评标准.md)复核。[完整报告](v0.15试训与对照.md) · [逐题原答](v0.15逐题原答.md)。✓ 表示通过，× 表示未通过。']
    marks={**OLD,'v014':load(D/'v014/passed.json'),'v015':load(OUT/'passed.json')}
    bonus=load(OUT/'extra_passed.json')
    for g,ps in {**GROUPS,'extra':prompts()}.items():
        extra=g=='extra'
        vs=['v014','v015'] if extra else list(MODELS)
        ds=matched(g,ps,vs)
        ids={v:(bonus[v] if extra else marks[v][g]) for v in vs}
        for v in vs:
            assert ids[v]==sorted(set(ids[v])) and all(1<=i<=len(ps) and ds[v]['outputs'][i-1]['stopped'] for i in ids[v])
        gained=sorted(set(ids['v015'])-set(ids['v014']))
        lost=sorted(set(ids['v014'])-set(ids['v015']))
        print(g,'gained',gained,'lost',lost)
        header='## '+LABELS[g]
        rows=['|序号|'+'|'.join(version(v) for v in vs)+'|','|---:|' + ':---:|'*len(vs)]
        raw+=[header]
        for i,prompt in enumerate(ps,1):
            rows+=['|'+str(i)+'|'+'|'.join('✓' if i in ids[v] else '×' for v in vs)+'|']
            raw+=[f'### {g} · {i}','~~~~text\n'+prompt+'\n~~~~']
            for v in vs:
                r=ds[v]['outputs'][i-1]
                raw+=[f"**{version(v)}**　{r['stop_type']} · {r['seconds']:.2f} 秒",'~~~~text\n'+r['response']+'\n~~~~']
        rows+=['|通过|'+'|'.join(f'{len(ids[v])}/{len(ps)}' for v in vs)+'|']
        table+=[header,'\n'.join(rows)]
    for v,m in marks.items():
        scores={k:len(m[k]) for k in GROUPS}
        print(v,scores,sum(scores.values()),'stops',Counter(o['stop_type'] for k in GROUPS for o in records(k,v)['outputs']))
        print('audit/compose/repair/reverse/solve/stem',[sum((i-1)%6==j for i in m['probes']) for j in range(6)])
    emit('逐题原答',raw)
    emit('计分表',table)
if __name__=='__main__':
    examples()
    if '--data-only' not in sys.argv:outputs()
