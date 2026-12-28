"""Make an inspection copy of the new and recovered material, with links to actual training tasks."""
from data_v004 import ROOT, OUT, DATA, read, write
from collections import defaultdict

TITLES=dict(full='完整命题',stem='仅写题干',reverse='按目标反推',solve='独立解答',audit='核查正确题解',repair='识别并纠错',rewrite='改编题目')

def main():
    bank=read(OUT/'bank.jsonl')
    selected=read(DATA/'train/hunan_v004.jsonl')
    lookup=defaultdict(list)
    for r in selected:
        lookup[r['parent']].append(TITLES[r['task']])
    out=['# 新增卷、复核题和新编题', '下列 102 份底稿用于回查。难度为整理时估计。改编文字与补解均未经过官方核验。每题末尾列出这次实际用到的训练任务。',
         '[试卷索引](../data/v004/source_index.jsonl) · [2019 年原文分题](../data/v004/raw/cs2019.jsonl) · [2021 年原文分题](../data/v004/raw/cs2021.jsonl) · [实际训练记录](../data/train/hunan_v004.jsonl)',
         '## 同一道题如何训练两种能力','下面是 NEW04-01 实际入选的两条对话。两条用了相同的三个点，动点范围不同。']
    for r in selected:
        if r['parent']=='NEW04-01':
            out+=['### '+TITLES[r['task']],'输入','~~~text\n'+r['messages'][1]['content']+'\n~~~','训练目标','~~~text\n'+r['messages'][2]['content']+'\n~~~']
    groups=[('2019 年长沙卷',lambda b:b['year']==2019,26),('2021 年长沙卷',lambda b:b['year']==2021,25),('旧卷复核改写',lambda b:b['origin']=='旧卷复核改写',15),('新编题',lambda b:b['provenance']=='synthetic',36)]
    for name,keep,count in groups:
        sub=[b for b in bank if keep(b)]
        assert len(sub)==count
        out.append('## '+name+f'（{count} 题）')
        for b in sub:
            k=b['id']
            out += [f"### {k} · {b['topic']} · 难度 {b['difficulty']}/5",
                b['label_origin']+'。'+b['edit'], '~~~text\n'+b['stem']+'\n\n【答案】'+b['answer']+'\n【解析】'+b['solution']+'\n~~~',
                '本次任务为'+'、'.join(lookup[k])+'。']
    write(ROOT/'reports/v0.04新增与复核.md','\n\n'.join(out)+'\n')

if __name__=='__main__':main()
