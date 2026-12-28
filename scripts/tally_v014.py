"""Reconcile manual judgements with complete raw outputs; summarize paired changes."""
from check_v014 import ROOT,OUT,MODELS,GROUPS,records,load
import json
OLD={
    'v009':dict(new=[1,5,6],fresh=[],transfer=[5,6],probes=[1,6,7,8,12,13,15,17,18,19,22,24]),
    'v012':dict(new=[6],fresh=[],transfer=[5,6,7],probes=[1,6,7,8,13,18,19,22,24]),
    'v013':dict(new=[6,8],fresh=[],transfer=[5],probes=[1,6,7,8,12,13,17,18,19,21,22,24])}
def tally():
    allmarks={**OLD,'v014':load(OUT/'passed.json')}
    labels={'new':'新增 8 项','fresh':'上轮自主命题','transfer':'迁移','probes':'固定回归'}
    head=['# 四版逐项计分','[事前判据](v0.14测评标准.md) · [旧版新题复核](v0.14旧版复核.md) · [逐题原答](v0.14逐题原答.md) · [分析](v0.14试训与对照.md)',
        '✓ 表示逐题复核通过，× 表示未通过。下表由人工判据记录汇总，不使用旧机械评分替代。']
    scores={}
    for v in MODELS:
        m=allmarks[v]
        assert m.keys()==GROUPS.keys()
        for g,prompts in GROUPS.items():
            rows=records(g,v)['outputs']
            assert [r['prompt'] for r in rows]==prompts
            assert m[g]==sorted(set(m[g]))
            assert all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in m[g])
        scores[v]={g:len(m[g]) for g in GROUPS}
        total=sum(scores[v].values())
        print(v,scores[v],total,total-1 if 22 in m['probes'] else total,
              'new design',sum(i<=4 for i in m['new']),'new audit',sum(i>4 for i in m['new']))
        print('fixed by type', [sum((i-1)%6==j for i in m['probes']) for j in range(6)])
    for g,prompts in GROUPS.items():
        lines=['|序号|v0.09|v0.12|v0.13|v0.14|','|---:|:---:|:---:|:---:|:---:|']
        for i in range(1,len(prompts)+1):
            lines.append('|'+str(i)+'|'+'|'.join('✓' if i in allmarks[v][g] else '×' for v in MODELS)+'|')
        lines.append('|通过|'+'|'.join(str(scores[v][g]) for v in MODELS)+'|')
        head+=['## '+labels[g],'\n'.join(lines)]
        a,b=[set(allmarks[v][g]) for v in ('v013','v014')]
        print(g,'gains',sorted(b-a),'lost',sorted(a-b))
    (ROOT/'reports/v0.14计分表.md').write_text('\n\n'.join(head)+'\n','utf8')
if __name__=='__main__':tally()
