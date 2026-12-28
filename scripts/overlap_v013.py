"""Screen overlap only. Do not interpret these text matches as originality scores."""
import re,unicodedata,sys
from difflib import SequenceMatcher
from check_v013 import read,load,OUT,ROOT,RUN,D,FRESH,TRANSFER,probes

def normalize(s):
    s=unicodedata.normalize('NFKC',s).replace('−','-').lower()
    return re.sub(r'[\s，。；、,.;:：_*$\\{}【】“”"？！!?]','',s)
def tokens(s):
    return {s[i:i+4] for i in range(len(s)-3)}
def nearest(g,h):
    a,b=[{k:tokens(v) for k,v in group.items()} for group in (g,h)]
    return max((round(len(x&y)/len(x|y),4),i,j) for i,x in a.items() for j,y in b.items() if x|y)
def bank(rows):
    return {r['id']:normalize(r['stem']) for r in rows}
def screen():
    old=read(D/'v012/bank.jsonl')
    selected=bank(read(OUT/'bank.jsonl'))
    train={**selected,**bank([r for r in old if r['split']=='train'])}
    held=bank([r for r in read(OUT/'raw.jsonl') if r['hold']])
    valid=bank([r for r in old if r['split']=='validation'])
    assert (len(train),len(held),len(valid))==(139,43,9)
    for name,ref in [('held',held),('validation',valid)]:
        assert not set(train.values())&set(ref.values())
        print('No equivalent normalized stems.',name,'highest 4-gram Jaccard:',nearest(train,ref))
    prompts={f'fresh-{i}':normalize(t) for i,t in enumerate(FRESH,1)}
    for version in ('v005','v012','v013'):
        rows=read(D/f'train/hunan_{version}.jsonl')
        texts={r['id']:normalize(r['messages'][1]['content']) for r in rows}
        assert not set(prompts.values())&set(texts.values())
        print(version,'fresh vs training requests: highest 4-gram Jaccard:',nearest(prompts,texts))
    return train
def check_outputs(train):
    report=['# v0.13 自主命题文字重合检查',
        '对新测的 8 条原答，取首次出现答案、解析等标记之前的文本。与本轮 139 道训练母题的题干逐一比较，列出最长连续相同片段。归一化统一全半角、大小写和减号，去掉空白及部分标点。常用表达也会匹配。缺少答案分隔符时可能包含原答的解法。',
        '此项只用于定位值得复读的样本，不计入成绩。不能识别同义改写、变换情境或只换参数的情况，也不能排除其他来源。未与完整历年题库或基座预训练数据比对。']
    for version in ('v009','v012','v013'):
        outputs=load(RUN/'fresh'/(version+'_normal.json'))['outputs']
        assert len(outputs)==8
        lines=['|序号|连续字符数|母题编号|相同片段|','|---:|---:|---|---|']
        for i,o in enumerate(outputs,1):
            stem=re.split(r'【答案】|答案[:：]|【解析】|解析[:：]|(?:^|\n)(?:答|解|证明)[:：]',o['response'],maxsplit=1)[0]
            a=normalize(stem)
            def longest(b):
                m=SequenceMatcher(None,a,b,autojunk=False).find_longest_match()
                return m.size,a[m.a:m.a+m.size]
            (n,s),key=max((longest(b),k) for k,b in train.items())
            lines.append(f'|{i}|{n}|{key}|\x60{s.replace("|","∣")}\x60|')
        report+=['## v0.'+version[-2:],'\n'.join(lines)]
    (ROOT/'reports/v0.13文字重合.md').write_text('\n\n'.join(report)+'\n','utf8')
if __name__=='__main__':
    train=screen()
    if '--data-only' not in sys.argv:check_outputs(train)
