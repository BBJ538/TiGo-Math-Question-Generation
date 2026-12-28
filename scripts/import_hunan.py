"""Read only the five fingerprinted files. No external requests or embedded object activation."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import re, json, sys, struct, io, xml.etree.ElementTree as ET
from prepare import ROOT, DATA, write, jsonl, extract, attr
from mathtype import MTEF
sys.path.insert(0,str(ROOT/".qa/docdeps"))
import olefile

FINGERPRINTS={
 2020:'0026259d366f1152677f93959a05816771c2a5218445779ea27895321acf6395',
 2022:'2e8a10f67a19c3fd6ec2e906e52ef147488bde0122c97cc7807f7cd62c373904',
 2024:'7362e985175fb32d016e485825194da7fefe935332f56503018ee1d44d90d6e5',
 2025:'c54ad6494dbfb2395865976333e87e1b691e141ad95334915180c279c05aa9fb',
 2026:'67065ec85a96c55460da5c3a6577ca1edffc73c81575824ec54409f6357dd850'
}
def read_docx(file,dest):
    blocks,refs,count=extract(file,dest)
    eq={}
    with ZipFile(file) as z:
        rel={x.get("Id"):x.get("Target") for x in ET.fromstring(z.read("word/_rels/document.xml.rels"))}
        body=ET.fromstring(z.read("word/document.xml")).find("{*}body")
        for obj in body.findall(".//{*}object"):
            rid=attr(obj.find(".//{*}imagedata"),'id')
            n=re.search(r'image(\d+)',rel[rid])[1]
            stream=rel[attr(obj.find(".//{*}OLEObject"),'id')]
            with olefile.OleFileIO(io.BytesIO(z.read("word/"+stream))) as ole:
                s=MTEF(ole.openstream("Equation Native").read()[28:]).text()
            if n in eq and eq[n]!=s:print("conflict",file.name,n,eq[n],s)
            eq[n]=s
    eq.update({2022:{"5":"的","25":"为","69":"为"},2024:{"2":".","59":"的"},2025:{"9":".","41":"的"}}.get(int(file.name[:4]),{}))
    return blocks,eq,count

def read_doc(file,dest):
    # Word binary file, piece table and preview ordering verified for this source.
    def u(b,i):return struct.unpack_from("<I",b,i)[0]
    (dest/"media").mkdir(exist_ok=True,parents=True)
    with olefile.OleFileIO(str(file)) as ole:
        w=ole.openstream("WordDocument").read()
        t=ole.openstream("1Table").read()
        p=u(w,418)
        assert t[p]==2
        pieces=(u(t,p+1)-4)//12
        chunks=[]
        for i in range(pieces):
            start=u(t,p+5+i*4)
            end=min(u(t,p+9+i*4),u(w,76))
            pos=u(t,p+5+4*(pieces+1)+8*i+2)
            compressed=pos&0x40000000
            pos=(pos&0x3fffffff)//(2 if compressed else 1)
            if start<end:
                chunks.append(w[pos:pos+(end-start)*(1 if compressed else 2)].decode("cp1252" if compressed else "utf-16le"))
        txt="".join(chunks)
        data=ole.openstream("Data").read()
        offsets=[m.start()-4 for m in re.finditer(b'\x44\x00\x64\x00'+bytes(6),data)]
        assert len(offsets)==txt.count("\x01")==378
        equations=sorted(s for s in ole.listdir() if s[-1]=="Equation Native")
        assert len(equations)==txt.count("EMBED")==346
        eq={}
        c=k=0
        def replace(m):
            nonlocal c,k
            p=offsets[c]
            c+=1
            pic=data[p:p+u(data,p)]
            if m[0].startswith('\x13'):
                b=ole.openstream(equations[k]).read()[28:]
                k+=1
                eq[str(c)]=MTEF(b).text()
                return f"〈式{c}〉"
            if c in (9,75,79,209,276):return {9:'【',75:'.',79:'的',209:'的',276:'的'}[c]
            i=pic.index(b'\x89PNG\r\n\x1a\n')
            j=pic.index(b'IEND\xaeB\x60\x82',i)+8
            (dest/f"media/image{c}.png").write_bytes(pic[i:j])
            return f"〈图{c}〉"
        text=re.sub(r'\x13 EMBED Equation.DSMT4 \x14\x01\x15|\x01',replace,txt)
        assert k==346 and '\x13' not in text
        blocks=[dict(block=i,text=s.replace('\x07','\t').replace('\x08','').strip()) for i,s in enumerate(text.split('\r'),1) if s.strip()]
        jsonl(dest/"blocks.jsonl",blocks)
        return blocks,eq,k

def import_paper(year,file):
    key=('HN' if year==2026 else 'CS')+str(year)
    dest=DATA/"extracted"/key.lower()
    digest=sha256(file.read_bytes()).hexdigest()
    if digest!=FINGERPRINTS[year]:raise ValueError(file)
    blocks,eq,ole_count=(read_doc if year==2020 else read_docx)(file,dest)
    if year==2020:
        # Product in sqrt(x²-1) in Q23. The next source line still needs review.
        eq["261"]=eq["261"].replace("\ue98f","·")
    for b in blocks:
        b["text"]=re.sub(r'〈式(\d+)〉',lambda m:eq.get(m[1],m[0]),b["text"])
    marker=False
    groups=[]
    for b in blocks:
        t=b['text']
        if re.match(r'^[一二三四]、',t):marker=True;continue
        if not marker:continue
        m=re.match(r'^(\d+)[.．]',t)
        if m and int(m[1])==len(groups)+1:groups.append([])
        if groups:groups[-1].append(b)
    assert len(groups)==(24 if year==2026 else 25)
    rows=[]
    for i,g in enumerate(groups,1):
        text='\n'.join(b["text"] for b in g).strip()
        stem,_,rest=re.sub(r'^\d+[.．]\s*','',text).partition("【答案】")
        answer,_,solution=rest.partition("【解析】")
        if year in [2020,2022]:assert answer.strip() and solution.strip(),(year,i)
        else:assert not rest
        opts={}
        if i<=(12 if year==2020 else 10):
            parts=re.split(r"(?:\n|\t)\s*([ABCD])(?:\.|．|〈式(?:2|9)〉)\s*",stem)
            if len(parts)==9:
                stem=parts[0]
                opts={k:v.strip() for k,v in zip(parts[1::2],parts[2::2])}
            else:print("options",year,i,repr(stem[:160]))
        typ="单选题" if i<=(12 if year==2020 else 10) else "填空题" if i<=16 else "解答题"
        figures={x:f"media/image{x}.png" for x in re.findall(r"〈图(\d+)〉",text)}
        assert all((dest/name).exists() for name in figures.values())
        rows.append(dict(id=f"{key}-{i:02}",year=year,number=i,type=typ,source=file.name,blocks=[g[0]["block"],g[-1]["block"]],
             question=stem.strip(),options=opts,answer=answer.strip() or None,solution=solution.strip() or None,figures=figures))
    write(dest/"formulas.json",json.dumps(eq,ensure_ascii=False,indent=2))
    write(dest/"manifest.json",json.dumps(dict(source=file.name,sha256=digest,ole_count=ole_count,questions=len(rows)),ensure_ascii=False,indent=2))
    jsonl(dest/"questions.jsonl",rows)
    missing=set(re.findall(r"〈式(\d+)〉",str(blocks)))
    if missing:raise ValueError((year,"Unresolved formulas",missing))
    print(year,len(rows),ole_count)
    return rows

if __name__=="__main__":
    for year in FINGERPRINTS:
        matches=[p for p in ROOT.glob("*.doc*") if str(year) in p.name and not p.name.startswith('~') and sha256(p.read_bytes()).hexdigest()==FINGERPRINTS[year]]
        assert len(matches)==1,year
        import_paper(year,matches[0])
