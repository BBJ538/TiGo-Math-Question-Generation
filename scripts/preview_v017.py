"""Rebuild tables from the review decisions and the original model outputs."""
import json,sys
from collections import Counter
from check_v017 import ROOT,D,OUT,RUN,TESTS,MODELS,paired,versions,read,load
from tally_v014 import OLD
from preview_v016 import LABELS as OLDLABELS,tag
R=ROOT/'reports'
LABELS={'logic17':'v0.17 辨错与命题',**OLDLABELS}
def write(name,body):
    path=R/('v0.17'+name+'.md')
    path.write_text('\n\n'.join(body)+'\n','utf8')
    print(path)

def samples():
    audit=read(OUT/'audit.jsonl')
    pairs=read(OUT/'pairs.jsonl')
    extra=read(D/'train/hunan_v017.jsonl')[368:]
    groups=dict(count='数量反推',price='单价反推',balls='不放回概率',axis='函数区间',mean='统计量',sim='相似比例')
    lines=['# v0.17 正反例与训练任务',
           '中转返回的原始数字和复算结果并列保存在[审查记录](../data/v017/audit.jsonl)。下列为实际用于监督学习的 48 组。每组的题干、完整题目与辨错共用已复核的条件。甲乙候选仅用于辨错任务，答案指出正确选项并解释差异。',
           '[训练清单](../data/v017/manifest.json) · [配对数据](../data/v017/pairs.jsonl) · [完整训练文件](../data/train/hunan_v017.jsonl) · [独立校验](../scripts/check_v017.py)']
    counts=['|类别|原数值合格|可复算修复|排除|采用原数值|采用复算值|','|---|---:|---:|---:|---:|---:|']
    for g,name in groups.items():
        c=Counter(a['status'] for a in audit if a['group']==g)
        used=Counter(a['status'] for a in audit if a['group']==g and a['used'])
        counts.append(f"|{name}|{c['exact']}|{c['repair']}|{c['reject']}|{used['exact']}|{used['repair']}|")
    lines+=['\n'.join(counts),'每类按返回顺序取前 8 组可验证且不重复的数据。统计题在必要时调整第三个不同值并反求末项。文字模板已去掉无图的“如图”、改正开口方向、整理填空表达。']
    for g,name in groups.items():
        lines+=['## '+name]
        for i,p in enumerate(pairs):
            if p['group']!=g:continue
            rows=extra[i*3:i*3+3]
            assert all(r['parent']==p['id'] for r in rows)
            lines+=['### '+p['id']]
            for title,r in zip(['纯题干','完整命题','辨错'],rows):
                q,a=[m['content'] for m in r['messages'][1:]]
                lines+=['**'+title+'**','~~~~text\n'+q+'\n\n'+a+'\n~~~~']
    write('训练样本',lines)
def report():
    marks={**OLD,**{v:load(D/v/'passed.json') for v in ['v014','v015','v016','v017']}}
    other={**load(D/'v015/extra_passed.json'),**{v:load(D/v/'extra_passed.json') for v in ['v016','v017']}}
    stems={**load(D/'v016/stem_passed.json'),'v017':load(OUT/'stem_passed.json')}
    logic=load(OUT/'logic_passed.json')
    raw=['# v0.17 七版同题原答','主测共 336 份，两个旧专项各 32 份，新专项 48 份。保留原始输出中的错误、重复和未经证实的来源。[复核](v0.17逐题复核.md) · [计分表](v0.17计分表.md)']
    table=['# v0.17 逐项计分','✓ 表示通过，× 表示未通过。“仅格式”表示没有附解但题意不完整或数学条件未满足。[事前判据](v0.17测评标准.md) · [复核](v0.17逐题复核.md) · [结论](v0.17试训与对照.md)']
    stops=Counter();n=0;totals={}
    for g,title in LABELS.items():
        ds=paired(g)
        vs=versions(g)
        ids={v:(logic[v] if g=='logic17' else other[v] if g=='extra' else stems[v]['full'] if g=='stem16' else marks[v][g]) for v in vs}
        for v in vs:
            rows=ds[v]['outputs']
            n+=len(rows)
            if g in marks[v]:stops[v]+=sum(not r['stopped'] for r in rows)
            assert ids[v]==sorted(set(ids[v])) and all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in ids[v])
            if g=='stem16':
                f=stems[v]['format']
                assert set(ids[v])<=set(f) and sorted(set(f))==f
                assert all(1<=i<=len(rows) and rows[i-1]['stopped'] for i in f)
        raw+=['## '+title]
        cols=['|序号|'+'|'.join(tag(v) for v in vs)+'|','|---:|'+':---:|'*len(vs)]
        for i,q in enumerate(TESTS[g],1):
            raw+=[f'### {g} · {i}','~~~~text\n'+q+'\n~~~~']
            cols.append('|'+str(i)+'|'+'|'.join('✓' if i in ids[v] else ('仅格式' if g=='stem16' and i in stems[v]['format'] else '×') for v in vs)+'|')
            for v in vs:
                r=ds[v]['outputs'][i-1]
                raw+=[f"**{tag(v)}**　{r['stop_type']} · {r['seconds']:.2f} 秒",'~~~~text\n'+r['response']+'\n~~~~']
        if g=='logic17':
            for label,lo,hi in [('辨错',1,6),('自主命题',7,12)]:
                cols.append('|'+label+'|'+'|'.join(str(sum(lo<=i<=hi for i in ids[v]))+'/6' for v in vs)+'|')
        if g=='stem16':cols.append('|含仅格式|'+'|'.join(str(len(stems[v]['format']))+'/8' for v in vs)+'|')
        cols.append('|通过|'+'|'.join(f'{len(ids[v])}/{len(TESTS[g])}' for v in vs)+'|')
        table+=['## '+title,'\n'.join(cols)]
        a,b=set(ids['v016']),set(ids['v017'])
        print(g,'gains',sorted(b-a),'losses',sorted(a-b))
    for v,m in marks.items():
        assert set(m)=={'new','fresh','transfer','probes'}
        totals[v]=dict(total=sum(map(len,m.values())),stops=stops[v],design=len(m['fresh'])+sum(i<=4 for i in m['new']),fixed=len(m['probes']),transfer=len(m['transfer']),audit=sum(i>4 for i in m['new']))
        print(v,totals[v])
    assert n==448
    write('逐题原答',raw);write('计分表',table)
    (OUT/'scores.json').write_text(json.dumps(dict(main=totals,extra=other,stem=stems,logic=logic),indent=2)+'\n','utf8')
if __name__=='__main__':
    samples()
    if '--samples-only' not in sys.argv:report()
