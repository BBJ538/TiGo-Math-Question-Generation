"""Extract the supplied Changsha 2023 paper. Standard library only, no OLE execution."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/cs2023"
PAPER = ROOT / "2023年湖南省长沙市中考数学真题（解析版）.docx"
SHA = "061ed5b516f3d964767e605aa305f808e10e8fb57941ba2c2ccc638408b7f422"
DATA = ROOT / "data"
EX = DATA / "extracted/cs2023"
HOLD = {4,9,14,19}
SKIP = {
    2:"选项为四个图标，纯文本模型无法直接判断。",
    24:"原解第（3）问用 BF=BO+OF、AF=OA-OF，未明确说明 F 在 O 另一侧时的处理。需独立核验图形位置和取值域。",
    25:"原解两处写 a₂=c₂，定义应推出 a₂=c₁。保留原文，待复核全题。",
}
SYSTEM = "你是初中数学命题教师。按要求编写一道条件充分、可独立作答的中考数学题。依次输出【题目】【答案】【解析】，单选题提供 A 至 D 四个选项。"
PIC = re.compile(r"〈图(\d+)〉")
def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text,encoding="utf-8",newline="\n")

def jsonl(path, rows):
    write(path,"".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows))

def attr(elem,key):
    return next(v for k,v in elem.attrib.items() if k.split("}")[-1]==key)

def extract(doc, dest):
    """Preserve Word body block numbers (1-based), equations, pictures, and table cells."""
    dest.mkdir(parents=True,exist_ok=True)
    refs = {}
    blocks = []
    with ZipFile(doc) as z:
        body=ET.fromstring(z.read("word/document.xml")).find("{*}body")
        rel={e.get("Id"):e.get("Target") for e in ET.fromstring(z.read("word/_rels/document.xml.rels"))}
        def render(e):
            kind=e.tag.split("}")[-1]
            if kind=="t":
                return e.text or ""
            if kind in ("imagedata","blip"):
                key=attr(e,"id" if kind=="imagedata" else "embed")
                name=rel[key]
                m=re.fullmatch(r"media/image(\d+)\.(png|jpeg|wmf)",name)
                if not m:
                    raise ValueError(name)
                n,ext=m.groups()
                refs[n]=name
                return ("〈式" if ext=="wmf" else "〈图")+n+"〉"
            if kind=="tab":return "\t"
            if kind=="br":return "\n"
            if kind=="tr":return "\t".join(render(c) for c in e.findall("{*}tc"))+"\n"
            text="".join(render(c) for c in e)
            if kind=="r":
                v=e.find("./{*}rPr/{*}vertAlign")
                if v is not None:
                    chars={"superscript":"⁰¹²³⁴⁵⁶⁷⁸⁹","subscript":"₀₁₂₃₄₅₆₇₈₉"}
                    text=text.translate(str.maketrans("0123456789",chars[attr(v,"val")]))
            return text
        for i,el in enumerate(body,1):
            text=render(el).strip(" \n")
            if text: blocks.append(dict(block=i,text=text))
        for name in refs.values():
            dest_file=dest/name
            dest_file.parent.mkdir(exist_ok=True)
            dest_file.write_bytes(z.read("word/"+name))
        count=len(body.findall(".//{*}OLEObject"))
    jsonl(dest/"blocks.jsonl",blocks)
    return blocks,refs,count

def split_questions(blocks):
    rows=[]
    headers=[]
    for block in blocks:
        t=block["text"]
        if re.match("[一二三四五]、",t):
            headers.append(t)
            continue
        if re.match(r"^\d+[.．]\s+",t):
            rows.append([block])
        elif rows:
            rows[-1].append(block)
    return rows,headers

def parse(group, no, refs):
    text="\n".join(b["text"].strip() for b in group)
    text=re.sub(r"^"+str(no)+r"[.．]\s+","",text,count=1)
    if len(text)==0 or re.match(r"^\d+\.",text): raise ValueError(no)
    parts=re.split("【答案】|【解析】|【分析】|【点睛】|【点评】",text)
    if len(parts)!=5 or parts[2].strip(): raise ValueError((no,parts))
    q,a,_,analysis,notes=map(str.strip,parts)
    analysis,solution=re.split(r"(?=【(?:详解|小问1详解)】)",analysis,maxsplit=1)
    options={}
    if no<=10:
        content=re.split(r"[\n\t]+([A-D])\.\s*",q)
        q=content[0]
        options={k:v.strip() for k,v in zip(content[1::2],content[2::2])}
        assert list(options)==list("ABCD") and len(content)==9 and a in options
    assert q and a and analysis.strip() and solution and notes
    return dict(id=f"CS2023-{no:02d}",number=no,source=PAPER.name,
                blocks=[group[0]["block"],group[-1]["block"]],
                type="单选题" if no<=10 else "填空题" if no<=16 else "解答题",
                points=3 if no<=16 else None,question=q,options=options,
                answer=a,analysis=analysis.strip(),solution=solution.strip(),notes=notes,
                figures={k:refs[k] for k in PIC.findall(text)})

def as_text(q):
    n=q["number"]
    stem=PIC.sub("",q["question"]).strip().replace("\n\n","\n")
    opts=q["options"].copy()
    if n==6:
        stem="直线 m∥n，点 B、C 在 m 上，点 A、D 在 n 上，射线 AD 与 BC 方向相反。已知 AB⊥AC，∠DAB=40°，则 ∠BCA 的度数为（　　）"
    if n==7:
        stem=stem.replace("每日最高气温的情况如图所示","从周日到周六的每日最高气温依次为 26、24、27、30、32、24、28（单位为 ℃）")
    if n==8:
        stem=stem.replace("（　　）","（　　）\n以下各项均在 -2 处画空心点，在 1 处画实心点。")
        opts=dict(A="从 -2 向右，从 1 向左",B="从 -2 向右，从 1 向右",C="从 -2 向左，从 1 向左",D="从 -2 向左，从 1 向右")
    if n==10:
        stem="商家准备了三张除文字外完全相同的卡片，分别写有“福”字、春联、灯笼。两位顾客先后从不透明袋子中各随机摸一张，按卡片领取礼品。第一位摸完后放回卡片并摇匀。两人恰好领取同一类礼品的概率是（　　）"
    if n==13:
        stem=stem.replace("如图，","").replace("点D在BA上","点D在射线BA上（D与B不重合）").replace("交BC","交射线BC")
    if n==14:
        stem=stem.replace("如图，","")
    if n==15:
        stem="点 A、B、C 在半径为 2 的圆 O 上，∠ACB=60°。过 O 作弦 AB 的垂线，垂足为 E，则 OE=_____。"
    if n==16:
        stem="地球赤道的周长约为 8 万里，火星的半径约为地球半径的 1/2。将两者均视为球体，则过火星球心的截面圆的周长约为 _____ 万里。"
    if n==19:
        stem=stem.replace("如图，在发射的过程中，飞船从地面O处发射","飞船从地面 O 处竖直上升，A、B 依次位于 O 正上方，雷达站 C 与 O 在同一水平地面上").replace("10 s后","10 s 后")
    if n==20:
        stem=stem.split("，并根据")[0]+"。已知 C、B、A 三组的频数分别为 54、60、24，B 组占 40%，A 组占 16%，C 组占 m%。\n（1）求 n 和 m。\n（2）求 D 组的频数。\n（3）求 B 组在扇形统计图中的圆心角度数。\n（4）把 A 组定为优秀，估计全校参赛学生中优秀的人数。"
    if n==21:
        stem=stem.replace("如图，","在△ABC中，").replace("垂足分别为D，E","垂足 D、E 分别在线段 AB、AC 内部")
    if n==23:
        stem=stem.replace("如图，在▱","在平行四边形").replace("交AB的延长线于点F","交AB的延长线于点F（B在线段AF内部）")
    if opts: stem+="\n"+"\n".join(f"{k}. {v}" for k,v in opts.items())
    return stem.replace("﹣","-")

def main():
    if hashlib.sha256(PAPER.read_bytes()).hexdigest()!=SHA:
        raise ValueError("原卷校验不符，不能复用本卷的公式编号和标注。")
    blocks,refs,count=extract(PAPER,EX)
    eq=dict(line.split(" ",1) for line in (CFG/"formulas.txt").read_text(encoding="utf8").splitlines())
    assert set(eq)=={k for k,v in refs.items() if v.endswith(".wmf")}
    for b in blocks:b["text"]=re.sub(r"〈式(\d+)〉",lambda m:eq[m[1]],b["text"])
    groups,headers=split_questions(blocks)
    assert len(groups)==25 and len(headers)==3 and count==518
    with (CFG/"items.psv").open(encoding="utf8") as f:
        items=[line.rstrip("\r\n").split("|",6) for line in f][1:]
    assert len(items)==len(groups)
    all_q=[]; train=[]; hold=[]; skip=[]
    preview=["# 长沙中考数学 · 首轮命题数据\n","难度为初步标注，满级 5。以下为训练和留出样本的文本版本，图形条件已改写。原始题目与解析另存。"]
    for n,(group,item) in enumerate(zip(groups,items),1):
        i,level,topic,related,task,answer,solution=item
        assert n==int(i)
        q=parse(group,n,refs)
        split="review" if n in SKIP else "holdout" if n in HOLD else "train"
        q.update(difficulty_estimate=int(level),topic=topic,related=related.split("、"),
                 prompt_goal=task,split=split,issues=[SKIP[n]] if n in SKIP else [])
        all_q.append(q)
        preview.append(f"\n## 第 {n} 题 · {topic} · "+dict(train="试训",holdout="同卷留出",review="暂缓")[split]+"\n")
        if n in SKIP:
            skip.append(q)
            preview.append(SKIP[n])
            continue
        assert solution and answer
        if n<=10: assert q["answer"]==answer
        prompt=f"中考数学｜{q['type']}｜难度 {level}/5｜考点：{topic}。{task}"
        stem=as_text(q)
        response=f"【题目】\n{stem}\n【答案】\n{answer}\n【解析】\n"+solution.replace("\\n","\n")
        assert not re.search(r"〈[图式]|见解析|如图|##|【点睛】",response)
        messages=[dict(role=k,content=v) for k,v in zip(["system","user","assistant"],[SYSTEM,prompt,response])]
        (train if split=="train" else hold).append(dict(id=q["id"],messages=messages))
        preview.extend([prompt,"\n"+response.replace("\n","  \n")])
    assert (len(train),len(hold),len(skip))==(18,4,3)
    jsonl(DATA/"annotated/cs2023.jsonl",all_q)
    jsonl(DATA/"train/cs2023.jsonl",train)
    jsonl(DATA/"validation/cs2023.jsonl",hold)
    jsonl(DATA/"review/cs2023.jsonl",skip)
    write(EX/"manifest.json",json.dumps(dict(file=PAPER.name,sha256=SHA,headers=headers,
          ole_count=count,formula_assets=len(eq),media=refs),ensure_ascii=False,indent=2))
    write(ROOT/"reports/逐题预览.md","\n".join(preview)+"\n")
    print(f"{len(all_q)} questions, {len(train)} train, {len(hold)} held out, {len(skip)} review")
if __name__=="__main__":
    main()
