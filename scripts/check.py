"""Regression checks for this one source, its editorial conversions and the local pilot."""
import hashlib
import json
import re
import statistics
import math
from collections import Counter
from fractions import Fraction
from prepare import ROOT, DATA, EX, HOLD, SKIP, PAPER, SHA

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    assert sha(PAPER)==SHA
    raw=rows(EX/"blocks.jsonl")
    assert sum(r["text"].count("〈式") for r in raw)==523
    manifest=json.loads((EX/"manifest.json").read_text(encoding="utf8"))
    assert len(manifest["media"])==379
    assert all((EX/f).is_file() for f in manifest["media"].values())
    data=rows(DATA/"annotated/cs2023.jsonl")
    assert [q["number"] for q in data]==list(range(1,26))
    assert [q["id"] for q in data]==[f"CS2023-{i:02d}" for i in range(1,26)]
    assert Counter(q["type"] for q in data)=={"单选题":10,"填空题":6,"解答题":9}
    assert all(q['points']==(3 if q['number']<=16 else None) for q in data)
    assert "".join(q["answer"] for q in data[:10])=="BDACACBADC"
    assert all(q["question"] and q["solution"] and q["analysis"] and q["answer"] for q in data)
    assert not any("〈式" in str(q) for q in data)
    assert "n²" in data[10]["question"] and "y₂" in data[-1]["answer"]
    assert "√(a₂-c₁)+" in data[-1]["question"]
    assert "a₂=c₂" in data[-1]["solution"]
    assert "S₁·S=(S₂)²" in data[23]["question"]
    print("OK source, 379 media references, 25 questions, 10 choice keys")
    a,b,c=[rows(DATA/d/"cs2023.jsonl") for d in ("train","validation","review")]
    assert {int(r["id"][-2:]) for r in b}==HOLD
    assert {r["number"] for r in c}==set(SKIP)
    assert Counter(r["id"] for r in a+b+c)==Counter(q["id"] for q in data)
    texts={}
    for r in a+b:
        n=int(r["id"][-2:])
        m=r["messages"]
        assert [x["role"] for x in m]==["system","user","assistant"]
        t=m[-1]["content"]
        assert re.fullmatch(r"【题目】\n.+\n【答案】\n.+\n【解析】\n.+",t,re.S)
        assert not any(x in t for x in ("〈图","〈式","如图","见解析","##","�"))
        if n<=10:
            assert re.findall(r"^([A-D])\. ",t,re.M)==list("ABCD")
        texts[n]=t
    print("OK split, 18 training + 4 validation + 3 review, no unresolved images in SFT")
    # Small source-specific sanity checks, not a formal proof checker.
    temps=list(map(int,re.search(r"依次为 ([0-9、]+)",texts[7])[1].split("、")))
    assert (statistics.median(temps),statistics.mode(temps),max(temps),temps[4]-temps[5])==(27,24,32,8)
    assert "1/3" in texts[10] and Fraction(sum(i==j for i in range(3) for j in range(3)),9)==Fraction(1,3)
    assert statistics.mean([10,9,10,8,8])==9 and "9 小时" in texts[12]
    assert (180-50)/2==65 and "65°" in texts[13]
    assert 2*Fraction(19,12)==Fraction(19,6) and "19/6" in texts[14]
    assert math.isclose(2*math.cos(math.pi/3),1) and "【答案】\n1\n" in texts[15]
    assert math.isclose(abs(-math.sqrt(2))+(-2023)**0-2*math.sin(math.pi/4)-.5**-1,-1)
    for x in [Fraction(-1,3),0,1,-5]:
        assert (2-x)*(2+x)-2*x*(x+3)+3*x*x==4-6*x
    assert round((4*math.sqrt(3)-4)/10,1)==.3
    assert 150-54-60-24==12 and 3000*.16==480 and 360*.4==144
    assert math.hypot(6,8)-6==4 and "BD=4" in texts[21]
    assert [(x,15-x) for x in range(16) if 3*x+15-x==41]==[(13,2)]
    assert min(m for m in range(27) if 3*m+2*(26-m)>=56)==4
    assert math.isclose(.5*6*6*math.sin(math.radians(120)),9*math.sqrt(3))
    print("OK selected arithmetic and geometry sanity checks")
    run=ROOT/"experiments/cs2023"
    if (run/"metrics.json").exists():
        info=json.loads((run/"metrics.json").read_text(encoding="utf8"))
        assert info["train_sha"]==sha(DATA/"train/cs2023.jsonl")
        assert info["validation_sha"]==sha(DATA/"validation/cs2023.jsonl")
        if "after" in info:
            assert sum(x["n"] for x in info["steps"])==18*info["epochs"]
            assert (ROOT/"models/adapters/TiGo-Math-ZK-v0.01/adapter_model.safetensors").stat().st_size>0
            print("OK training input hashes, update counts and adapter")
        if (run/"generations.json").exists():
            results=json.loads((run/"generations.json").read_text(encoding="utf8"))
            for k,v in results["reloaded"]["per_question"].items():
                assert abs(info["after"]["per_question"][k]-v)<.005
            assert len(results["examples"])==3
            assert all(x["adapter"]["prompt"]==x["base"]["prompt"] for x in results["examples"])
            print("OK reload and three paired generations")
if __name__=="__main__":run()
