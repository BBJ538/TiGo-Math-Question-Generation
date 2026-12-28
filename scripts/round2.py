"""Run v0.02 separately, reusing the baseline implementation and fixed generation tests."""
import argparse,json
import pilot as p
from peft import PeftModel
from prepare import ROOT

p.DATASET="hunan_v002"
p.OUT=ROOT/"models/adapters/TiGo-Math-ZK-v0.02"
p.RUN=ROOT/"experiments"/p.DATASET
p.CARD=ROOT/"configs/hunan/model-card.md"
PREV=ROOT/"models/adapters/TiGo-Math-ZK-v0.01"

def compare(base,tok):
    old=json.loads((ROOT/"experiments/cs2023/generations.json").read_text(encoding="utf8"))
    metrics=json.loads((p.RUN/"metrics.json").read_text(encoding="utf8"))
    valid,_=p.dataset(tok,"validation")
    model=PeftModel.from_pretrained(base,p.OUT,is_trainable=False)
    result=dict(reloaded=p.evaluate(model,valid),examples=[])
    assert abs(result["reloaded"]["mean"]-metrics["after"]["mean"])<0.005
    print("Reloaded",result["reloaded"],flush=True)
    for i,prompt in enumerate(p.PROBES):
        assert old["examples"][i]["adapter"]["prompt"]==prompt
        new=p.generate(model,tok,prompt,320)
        result["examples"].append(dict(v001=old["examples"][i]["adapter"],v002=new))
        p.save(p.RUN/"generations.json",result)
        print(new,flush=True)

def test(base,tok):
    rows,digest=p.dataset(tok,"test")
    assert all(r[0].startswith('HN2026') for r in rows)
    result=dict(text_questions=len(rows),sha256=digest,base=p.evaluate(base,rows))
    model=PeftModel.from_pretrained(base,PREV,is_trainable=False)
    result["v001"]=p.evaluate(model,rows)
    model.load_adapter(p.OUT,adapter_name="v002")
    model.set_adapter("v002")
    result["v002"]=p.evaluate(model,rows)
    p.save(p.RUN/"heldout.json",result)
    print({k:result[k]["mean"] for k in ("base","v001","v002")})

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["train","compare","test","ask"])
    parser.add_argument("--prompt",default=p.PROBES[0])
    args=parser.parse_args()
    if args.action=="train" and (p.OUT/"adapter_model.safetensors").exists():
        raise FileExistsError(p.OUT)
    base,tok=p.load()
    if args.action=="train":p.train(base,tok)
    elif args.action=="compare":compare(base,tok)
    elif args.action=="test":test(base,tok)
    else:print(p.generate(PeftModel.from_pretrained(base,p.OUT),tok,args.prompt,640)["response"])
