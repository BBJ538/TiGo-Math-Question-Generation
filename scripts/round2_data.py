"""Build the mixed-year dataset. The training split never depends on 2026 labels."""
import json,re
from collections import Counter
from prepare import ROOT,DATA,SYSTEM,jsonl,write
CFG=ROOT/"configs/hunan"
NAME="hunan_v002"
def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]

def labelmap(y):
    result={}
    for line in (CFG/f"{y}.psv").read_text(encoding="utf8").splitlines():
        if not line:continue
        n,topic,d,ans,reason,*extra=line.replace("\\n","\n").split("|")
        assert len(extra)<=1 and int(n) not in result
        result[int(n)]=(topic,int(d),ans,reason,extra[0] if extra else None)
    return result

ISSUES={
 (2020,3):"原数 632400000000=6.324×10¹¹，四项均写 6.234，不能直接选 A。",
 (2020,23):"源解开方化简前后 x+1 与 x-1 不一致，暂不采用。",
 (2020,24):"源答案写 0＜c＜0，区间为空。需复核系数和全部小问。",
 (2024,1):"图案选项需要视觉识别。",(2025,2):"三视图依赖原图。",
 (2024,10):"正文垂足字母 P 与 AF 及图示 F 不一致，补解按 F 处理。",
 (2024,25):"正文 m·EF 与注释 m 倍 EP 冲突，补解采用 EF。",
 (2026,5):"若 ab=1，所有候选指数均成立。按恒等式理解才可选 B。",
}
def edited(q,label):
    topic,d,ans,reason,newstem=label
    n,y=q['number'],q['year']
    stem=newstem or re.sub('〈图[0-9]+〉','',q['question']).strip().replace("如图，","").replace("^°","°")
    if (y,n)==(2020,7):
        opts=dict(A="x≤-2 或 x>1",B="x≤-2 或 x>2",C="x≤0 或 x>2",D="-2≤x<2")
    else:opts=q['options']
    if opts:
        assert list(opts)==list('ABCD') and (ans in opts or (y,n)==(2026,5)), q["id"]
        if q['answer']:assert q['answer']==ans
        stem+="\n"+"\n".join(f"{k}. {v}" for k,v in opts.items())
    if (y,n)==(2020,5):stem=stem.replace('1/10⁶t²','(1/10⁶)·t²')
    if (y,n)==(2025,7):reason="由 EB∥GF，∠GFE=∠BEF=70°，所以 ∠GEF=180°-70°-50°=60°，选 B。"
    if (y,n)==(2022,9):stem=stem.replace("∠P","∠APB")
    q.update(topic=topic,difficulty_estimate=d,edited_answer=ans,edited_solution=reason,
             label_origin="原卷答案与整理解析" if q["answer"] else "独立补解，非原卷答案",
             text_version=stem if not re.search('〈图|如图|图[1234]|见图',stem) else None)
    if q["split"] not in ("train","test") or not q["text_version"]:return None
    requirement={"单选题":"设置四个不同选项，确保恰有一项符合题意。","填空题":"给出完整条件并设置填空。","解答题":"写清问题并给出完整解答。"}[q["type"]]
    if len(re.findall('（[1-5]）',stem))>=2:requirement="设计递进小问并逐问解答。"
    prompt=f"中考数学｜{q['type']}｜难度 {d}/5｜考点：{topic}。{requirement}"
    target=f"【题目】\n{stem}\n【答案】\n{ans}\n【解析】\n{reason}"
    assert not re.search('〈图|〈式|见解析|如图|##|�|[\ue000-\uf8ff]',target),q['id']
    return dict(id=q["id"],messages=[dict(role=r,content=t) for r,t in zip(["system","user","assistant"],[SYSTEM,prompt,target])])

def build(include_test=True):
    allrows=rows(DATA/"annotated/cs2023.jsonl")
    train=rows(DATA/"train/cs2023.jsonl")
    valid=rows(DATA/"validation/cs2023.jsonl")
    test=[]
    for q in allrows:
        q.update(year=2023,label_origin="原卷答案与整理解析")
        if q['split']=='holdout':q['split']='validation'
    for y in (2020,2022,2024,2025,2026):
        if y==2026 and not include_test:continue
        key=("hn" if y==2026 else "cs")+str(y)
        labels=labelmap(y)
        raw=rows(DATA/f"extracted/{key}/questions.jsonl")
        if y>=2024:assert len(labels)==len(raw)
        for q in raw:
            n=q["number"]
            reason=ISSUES.get((y,n))
            if not reason and n not in labels:reason="保留图题或综合题原卷解析，尚未整理成独立的纯文本样本。"
            if not reason and n>=24 and y!=2026:reason="综合证明或新定义题，补解需进一步复核。"
            q.update(split="test" if y==2026 else "review" if reason else "train",
                     issues=[reason] if reason else [],label_origin="仅保留原卷")
            if n in labels:
                item=edited(q,labels[n])
                if q["split"]=="train":
                    assert item is not None,q["id"]
                    train.append(item)
                if q["split"]=="test" and item and not reason:test.append(item)
            allrows.append(q)
    allrows.sort(key=lambda q:(q["year"],q["number"]))
    print(Counter((r["year"],r["split"]) for r in allrows))
    assert all(row['id'][:2]=='CS' for row in train+valid)
    assert len(set(row['id'] for row in train+valid))==len(train)+len(valid)
    assert len({r["messages"][-1]["content"].split("【答案】")[0] for r in train+valid})==len(train)+len(valid)
    jsonl(DATA/f"train/{NAME}.jsonl",train)
    jsonl(DATA/f"validation/{NAME}.jsonl",valid)
    if not include_test:return
    jsonl(DATA/f"annotated/{NAME}.jsonl",allrows)
    jsonl(DATA/f"review/{NAME}.jsonl",[r for r in allrows if r['issues']])
    jsonl(DATA/"test/hn2026_full.jsonl",[r for r in allrows if r["year"]==2026])
    jsonl(DATA/f"test/{NAME}.jsonl",test)
    jsonl(DATA/"supplemental/solutions.jsonl",[r for r in allrows if r["year"]>=2024])
    print("train",len(train),"validation",len(valid),"text test",len(test))
    md=["# 湖南数学真题补解稿","以下为独立推导的参考答案和解题过程，原文件不附答案。原题与补解分开保存。图号链接指向对应卷子的插图。题干有歧义时，在题号下单列说明。原卷的排版、用词和题号以 Word 文件为准。","## 选择题速查","","| 年份 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |\n|---|---|---|---|---|---|---|---|---|---|---|\n"+"\n".join("| "+str(y)+" | "+" | ".join("有歧义" if (y,q["number"])==(2026,5) else q["edited_answer"] for q in allrows if q["year"]==y and q["number"]<=10)+" |" for y in [2024,2025,2026])]
    for q in allrows:
        if q["year"]<2024:continue
        n=q["number"]
        if n==1:md.append(f'## {q["year"]} 年'+("湖南卷" if q["year"]==2026 else "长沙卷"))
        md.append(f'### 第 {n} 题　{q["topic"]}')
        if q["issues"]:md.append("**复核提示**　"+q["issues"][0])
        text=q['question']+"\n"+"\n".join(f"{k}. {v}" for k,v in q["options"].items())
        text=text.replace('|','｜').replace('<','＜').replace('_','＿').replace('>','＞')
        for num,path in q["figures"].items():
            text=text.replace(f'〈图{num}〉',f'[图 {num}](../data/extracted/{q["id"].split("-")[0].lower()}/{path})')
        detail=q['edited_solution']
        if (q['year'],n)==(2025,7):detail="由对顶角相等得 ∠BEF=∠1、∠EGF=∠2。"+detail
        if (q['year'],n)==(2024,8):detail="图中 ∠1 即 ∠CAD。"+detail
        if (q['year'],n)==(2024,10):detail="以下按图中垂足 F 计算。"+detail
        md.extend([text.strip().replace("\n","  \n"),"**参考答案**　"+q['edited_answer'],detail.replace("\n","  \n")])
    write(ROOT/"reports/2024至2026补解.md","\n\n".join(md)+"\n")
if __name__=="__main__":build()
