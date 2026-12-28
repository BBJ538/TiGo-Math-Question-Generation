"""Check the comparison records and derive the independent reference for prompt 3."""
from pathlib import Path
import hashlib
import json
from sympy import Matrix, Rational, diff, solve, symbols, expand

root=Path(__file__).resolve().parents[1]
run=root/'experiments/parabola_4b'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def reference(left,right,c):
    """Input roots left < 0 < right and y-intercept c > 0. Use the signed double area."""
    assert left<0<right and c>0
    t=symbols('t',real=True)
    f=expand(Rational(c,left*right)*(t-left)*(t-right))
    assert (f.subs(t,left),f.subs(t,right),f.subs(t,0))==(0,0,c)
    area=expand(Matrix([[0,c,1],[right,0,1],[t,f,1]]).det()/2)
    assert area.subs(t,right)==area.subs(t,0)==0 and diff(area,t,2)<0
    x,=solve(diff(area,t),t)
    assert 0<x<right and f.subs(t,x)>0
    return f,area,x,f.subs(t,x),area.subs(t,x)

def check():
    files={k:read(run/(k+".json")) for k in ("v002","base4b","tuned4b")}
    old=files["v002"]
    for k,r in files.items():
        assert r["model"]==k and len(r["outputs"])==3
        for setting in ("limit","do_sample","thinking","system","quantization","gpu"):
            assert old[setting]==r[setting]
        assert [o["prompt"] for o in old["outputs"]]==[o["prompt"] for o in r["outputs"]]
        assert all(0<o["tokens"]<=640 and o["response"].strip() for o in r["outputs"])
        assert r["resource_use"]["torch_peak_allocated_mib"]>0
        if k!='base4b':
            adapter='TiGo-Math-ZK-v0.02' if k=='v002' else 'TiGo-Math-ZK-4B-v0.02'
            path=root/'models/adapters'/adapter
            assert sha(path/'adapter_model.safetensors')==r["adapter_sha"]
            assert read(path/'adapter_config.json')["base_model_name_or_path"]=="Qwen/"+r["base"]
        print(k, "seconds", sum(o["seconds"] for o in r["outputs"]),
              "tokens", sum(o["tokens"] for o in r["outputs"]),
              "stopped",[o["stopped"] for o in r["outputs"]],r["resource_use"])
    assert files["base4b"]["revision"]==files["tuned4b"]["revision"]
    a,b=read(root/"experiments/hunan_v002/metrics.json"),read(run/"training/metrics.json")
    for key in ("train_sha","validation_sha","train","holdout","epochs","batch_size","gradient_accumulation","seed","lr","max_length"):
        assert a[key]==b[key]
    for folder in ("train","validation"):
        assert sha(root/"data"/folder/"hunan_v002.jsonl")==b[folder+"_sha"]
    assert len(b["steps"])==len(a["steps"])==39
    assert sum(s['n'] for s in b['steps'])==303
    assert b['base']=='Qwen/Qwen3-4B'
    for f in ("tokenizer.json","tokenizer_config.json","generation_config.json","merges.txt","vocab.json"):
        assert sha(root/"models/base/Qwen3-4B"/f)==sha(root/"models/base/Qwen3-1.7B"/f)
    print("OK: inputs, weights, training data, settings, comparison and reference")
if __name__=='__main__':
    f,area,x,y,m=reference(-2,3,6)
    assert (x,y,m)==(Rational(3,2),Rational(21,4),Rational(27,8))
    print("Reference for 4B base prompt 2:",f,area,x,y,m)
    f,area,x,y,m=reference(-1,3,3)
    assert (x,y,m)==(Rational(3,2),Rational(15,4),Rational(27,8))
    print("Reference:",f,area,x,y,m)
    check()
