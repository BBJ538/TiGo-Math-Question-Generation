"""Local invariants and independent spot checks. Excludes automatic proof grading."""
from prepare import ROOT,DATA
from round2_data import NAME,rows
from fractions import Fraction as F
from hashlib import sha256
from math import sqrt,isclose
import json,statistics,re
from collections import Counter
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def run():
    papers=rows(DATA/f"annotated/{NAME}.jsonl")
    assert len(papers)==len({r['id'] for r in papers})==149
    assert Counter(x['split'] for x in papers)==dict(train=101,review=20,test=24,validation=4)
    for src in (DATA/"extracted").glob("*/manifest.json"):
        manifest=json.loads(src.read_text(encoding="utf8"))
        file=ROOT/(manifest.get("source") or manifest["file"])
        assert digest(file)==manifest["sha256"]
    for q in papers:
        y=q["year"]
        assert bool(q['answer'])==bool(q["solution"])==(y<2024)
        if y>=2024:
            assert q['edited_answer'] and q['edited_solution'] and "独立补解" in q["label_origin"]
        assert not re.search('〈式|[\ue000-\uf8ff]|�',json.dumps(q,ensure_ascii=False))
        for p in q["figures"].values():
            assert (DATA/"extracted"/q["id"][:6].lower()/p).is_file()
    print("OK 149 rows, source fingerprints, answer provenance and figure references")
    exp=ROOT/"experiments"/NAME
    metrics=json.loads((exp/"metrics.json").read_text())
    hold=json.loads((exp/"heldout.json").read_text())
    assert len(metrics["steps"])==39 and sum(x["n"] for x in metrics["steps"])==303
    for part,expected in [("train",metrics["train_sha"]),("validation",metrics["validation_sha"]),("test",hold["sha256"])]:
        p=DATA/f"{part}/{NAME}.jsonl"
        assert digest(p)==expected
        samples=rows(p)
        ids={q["id"] for q in papers if q["split"]==part}
        assert len(samples)==len(ids)-(5 if part=="test" else 0)
        for item in samples:
            assert item["id"] in ids
            msg=item["messages"]
            text=msg[-1]["content"]
            assert [x["role"] for x in msg]==['system','user','assistant']
            assert re.fullmatch("【题目】\n.+\n【答案】\n.+\n【解析】\n.+",text,re.S)
            assert not re.search('〈图|〈式|如图|见图|见解析|##',text)
            if "单选题" in msg[1]["content"]:
                assert re.findall(r'^([ABCD])\. ',text,re.M)==list('ABCD')
        assert all((r['id'].startswith("HN2026"))==(part=="test") for r in samples)
    pairs=json.loads((exp/"generations.json").read_text(encoding="utf8"))
    assert len(pairs["examples"])==3 and abs(pairs['reloaded']['mean']-metrics['after']['mean'])<0.005
    assert all(t["v001"]["prompt"]==t["v002"]["prompt"] for t in pairs["examples"])
    print("OK exact dataset hashes, training counts, disjoint splits, model reload and controls")
    sup=rows(DATA/"supplemental/solutions.jsonl")
    assert len(sup)==74
    ans={(r["year"]%100,r["number"]):r["edited_answer"] for r in sup}
    assert ans[24,5]=='B' and statistics.median([9.5,9.2,9.6,9.4,9.5,8.8,9.4])==9.4
    assert ans[24,16].startswith(str(next(b for b in range(2005,2014) if any(100*d+2024-b==915 for d in range(1,10)))))
    m=F(5,2)
    assert 2*m-m*(m-2)+(m+3)*(m-3)==1 and '得 1' in ans[24,18]
    assert 300+2*200==700 and 2*300+3*200==1200
    assert max(t for t in range(201) if 300*t+200*(200-t)<=50000)==100 and '100 件' in ans[24,22]
    for t,m2 in ((F(2),F(2)),(F(5,3),F(6,5))):
        assert sorted([1,(t+1)/(t-1),m2*t/(t-1)])==[1,3,4]
    x=F(5,4)
    assert 3/(x+1)==2/(2*x-1) and '5/4' in ans[25,13]
    assert (12*6+10*4,12*4+10*2)==(112,68)
    assert min(t for t in range(6001) if 4*t+2*(6000-t)>=16000)==2000 and '2000' in ans[25,22]
    for a in map(F,[1,2,3,5,10]):
        b=2/a
        assert 2/(2+a)+2/(2+b)==a/(1+a)+b/(1+b)
    assert [v for v in [-2,2,3,4] if (1*1)**v==1]==[-2,2,3,4]
    assert 10*1.2*sqrt(2)+9*.6+1<=23.4 and 6*1.2*sqrt(2)+5*.6+1<=14.4
    assert [t for t in (1,F(9,5)) if 0<t<1.5 and 5*t*t-14*t+9==0]==[1]
    assert F(7,2)*F(1,2)/3+F(7,2)==F(49,12)
    print("OK supplemental answers and selected numeric/constraints checks")
    if (exp/"extra.json").exists():
        extra=json.loads((exp/"extra.json").read_text(encoding="utf8"))
        assert len(extra)==5
        print("OK five additional raw probes")
if __name__=="__main__":run()
