"""Generate reviewable examples and side-by-side uncorrected responses."""
import sys
from collections import Counter
from check_v014 import ROOT,RUN,OUT,data,matched,read,load
R=ROOT/'reports'
def write(title,parts):
    p=R/('v0.14'+title+'.md')
    p.write_text('\n\n'.join(parts)+'\n','utf8')
    print(p)
def samples():
    items=read(OUT/'bank.jsonl')
    tasks=read(OUT/'new_tasks.jsonl')
    idx={r['id']:r for r in read(ROOT/'data/v013/index.jsonl')}
    sources=Counter(b['source_id'] for b in items)
    parts=['# v0.14 命题、验算与纠错样本',
        '以下 64 道题是根据候选试卷中的情境或知识点重新构造的训练样本。题目、数据、解法及错误示范由本轮脚本生成，不能视为原卷的逐字题目，也不是模型测评输出。',
        '每个样本有 4 条训练任务。完整命题和错误修正各 1 条，再配反向命题或只写题干 1 条、独立解答或审核正确解法 1 条。表格中的编号对应 [来源索引](../data/v013/index.jsonl)。',
        '\n'.join(['|参考题号|原文件及行号|变式数|','|---|---|---:|']+[f"|{k}|\x60{idx[k]['source']}\x60 第 {idx[k]['line']} 行|{sources[k]}|" for k in sorted(sources)])]
    for k,title in [('buy','两次采购'),('bus','满座租车'),('stats','中位数与众数'),('draw','不放回抽球'),
                    ('bags','两袋独立抽取'),('line','正截距'),('arc','区间最值'),('profit','整数售价')]:
        parts+=['## '+title]
        for b in items:
            if b['kind']!=k:continue
            related=[r for r in tasks if r['parent']==b['id']]
            prompt=next(r['messages'][1]['content'] for r in related if r['task']=='compose')
            parts += [f"### {b['id']}　参考 {b['source_id']}",'**要求**　'+prompt,
                '**题干**　'+b['stem'],'**答案**　'+b['answer'],'**解法**　'+b['work'],'**复核**　'+b['verify'],
                '**故意设置的错误**　'+b['fault'],'**纠错依据**　'+b['reason']]
    write('训练样本',parts)
def preview():
    parts=['# v0.14 四版逐题原答','同一项按版本顺序展示。每版仅生成一次，保留复读中止和错误。题号在每组内从 1 开始。[判据](v0.14测评标准.md) · [对照报告](v0.14试训与对照.md)']
    for g,ds in matched():
        parts+=['## '+dict(new='新增 8 项',fresh='上轮自主命题 8 项',transfer='迁移 8 项',probes='固定回归 24 项')[g]]
        for i,q in enumerate(ds['v009']['outputs']):
            parts += [f'### {g} · {i+1}','~~~~text\n'+q['prompt']+'\n~~~~']
            for v,d in ds.items():
                r=d['outputs'][i]
                parts += [f"**v0.{v[-2:]}**　{r['stop_type']} · {r['seconds']:.2f} 秒",'~~~~text\n'+r['response']+'\n~~~~']
    write('逐题原答',parts)
if __name__=='__main__':
    data()
    samples()
    if '--data-only' not in sys.argv:preview()
