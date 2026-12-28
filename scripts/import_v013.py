"""Read supplied papers as text, retaining offsets, provenance and unmodified source hashes."""
import json,hashlib,re,collections
from pathlib import Path
from experiment_v013 import OUT
BASE=Path(__file__).resolve().parents[1]/'source-papers'
FOLDERS=['长沙中考数学2015-2018','湖北中考数学近五年']
CODE={'长沙':'CS','武汉':'WH','黄冈':'HG','襄阳':'XY'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(rows):return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
def read(p):return [json.loads(s) for s in p.read_text('utf8').splitlines()]
def put(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_text('utf8')==s,p
    else:p.write_text(s,'utf8')
def papers():
    index=[]
    for folder in FOLDERS:
        for p in sorted((BASE/folder).rglob('*-中考数学*.md')):
            city,year,_=p.name.split('-',2)
            code=CODE[city]+year
            text=p.read_text('utf-8-sig')
            matches=list(re.finditer(r'^###\s*第\s*(\d+)\s*题([^\n]*)',text,re.M))
            assert matches,code
            base=dict(paper=code,source=str(p.relative_to(BASE)),sha=sha(p),city='湖北省统考' if code=='HG2024' else city,year=int(year),hold=code in ['CS2018','HG2024'])
            out=[]
            for i,m in enumerate(matches):
                n=int(m[1])
                body=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]
                body=re.split(r'^##\s',body,maxsplit=1,flags=re.M)[0].strip()
                parts=re.split(r'\*\*(?:答案|解析)\*\*\s*[:：]?',body,maxsplit=2)
                st,ans,sol=(parts+['',''])[:3]
                typ=re.findall(r'^##\s*[一二三四]、(选择|填空|解答)',text[:m.start()],re.M)
                flags=[]
                if re.search(r'如图|下图|图中|右图|见图|见原卷|图所示|（图|图象如|图形如|> 图|下列图',st):flags.append('图形')
                if not ans.strip() or not sol.strip():flags.append('待拆分')
                if re.search('不清|不详|无法辨认|有误|有误差|校勘|矛盾|缺失|疑似|缺页|待核|详见原卷',body):flags.append('需核对')
                item=dict(**base,id=f'{code}-{n:02}',number=n,line=text.count('\n',0,m.start())+1,title=m[2],type=typ[-1] if typ else '?',
                          stem=st.strip(),answer=ans.strip(),solution=sol.strip(),flags=flags,
                          origin='文件注明自解' if '自解' in body+m[2] or code in ('CS2016','XY2019','XY2022','HG2022','HG2023') or code=='CS2017' and n<23 or code=='CS2015' and n==26 else '随卷材料，未经官方复核')
                out.append(item)
            print(code,len(out),collections.Counter(r['type'] for r in out),[r['number'] for r in out if '待拆分' in r['flags']])
            assert [r['number'] for r in out]==list(range(8 if code=='CS2018' else 1,out[-1]['number']+1))
            index.extend(out)
    assert len({r['paper'] for r in index})==18 and len({r['id'] for r in index})==len(index)
    print('total',len(index),'hold',sum(x['hold'] for x in index))
    return index
if __name__=='__main__':
    rows=papers()
    put(OUT/'raw.jsonl',dump(rows))

