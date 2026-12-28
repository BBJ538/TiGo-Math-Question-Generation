"""Make source indexes and paired raw generations readable as Markdown."""
from collections import Counter
from itertools import groupby
import sys
from check_v013 import data,matched,ROOT,OUT,read,load
R=ROOT/'reports'
def write(name,lines):
    p=R/('v0.13'+name+'.md')
    p.write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    print(p)
def bank():
    items=sorted(read(OUT/'bank.jsonl'),key=lambda r:r['id'])
    idx=read(OUT/'index.jsonl')
    head=['# v0.13 跨地区训练样本','共 88 道。编号对应用户提供的试卷文件，行号指向原题标题。48 道解答题经改编，40 道填空题保留原题或补充条件。已重写解析，难度为整理时估计。这里只展示入训题。[来源索引](../data/v013/index.jsonl)保留全部题目的位置、来源说明和用途。']
    rows=['|试卷编号|来源|已提取|解答改编|填空整理|候选未用|整卷留出|','|---|---|---:|---:|---:|---:|---:|']
    for paper,group in groupby(sorted(idx,key=lambda r:r['paper']),key=lambda r:r['paper']):
        g=list(group); use=Counter(r['use'] for r in g)
        count=Counter(r['type'] for r in items if r['paper']==paper)
        rows.append(f"|{paper}|{g[0]['city']}|{len(g)}|{count['解答题']}|{count['填空题']}|{use['reserve']}|{use['hold']}|")
    head+=['\n'.join(rows),'长沙 2018 年卷只保留有题干的第 8 至 26 题。HG2024 按材料标注为湖北省统考。来源标记用于说明解析的出处，不能证明解答已经官方审核。']
    for paper,group in groupby(items,key=lambda b:b['paper']):
        g=list(group)
        head+=[f'## {paper}',f"原文件 \x60{g[0]['source']}\x60"]
        for b in g:
            head += [f"### {b['id']}　{b['topic']}",f"第 {b['line']} 行 · {b['original_label']} · {b['type']} · 难度 {b['difficulty']}/5",
                     '**命题要求**　'+b['brief'],b['stem'],'**答案**　'+b['answer'],'**解析**　'+b['solution']]
    write('跨区样本',head)
def generations():
    lines=['# v0.13 三版逐题原答','每项均为本地普通模式单次输出，保留算错、漏问与异常中止的内容。各版使用相同请求和推理设置。对照 [复核规则](v0.13测评标准.md) 阅读。']
    for key,records in matched():
        lines+=['## '+dict(fresh='本轮自主命题 8 项',transfer='上轮迁移 8 项',probes='固定回归 24 项')[key]]
        for i,answers in enumerate(zip(*(r['outputs'] for r in records)),1):
            lines += [f'### {key} · {i}','~~~~text\n'+answers[0]['prompt']+'\n~~~~']
            for v,o in zip(['v0.09','v0.12','v0.13'],answers):
                lines += [f"**{v}**　{o['stop_type']} · {o['seconds']:.2f} 秒",'~~~~text\n'+o['response']+'\n~~~~']
    write('逐题原答',lines)
if __name__=='__main__':
    data()
    bank()
    if '--data-only' not in sys.argv:generations()
