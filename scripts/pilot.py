"""Local QLoRA pilot. No remote code, tracking, or network access required."""
import argparse
import hashlib
import json
import os
import random
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from prepare import SYSTEM, ROOT, write

BASE=ROOT/"models/base/Qwen3-1.7B"
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
OUT=ROOT/"models/adapters/TiGo-Math-ZK-v0.01"
RUN=ROOT/"experiments/cs2023"
DATASET="cs2023"
CARD=ROOT/"configs/cs2023/model-card.md"
SEED=2023
PROBES=[
    "中考数学｜填空题｜难度 1/5｜考点：算术平均数。以课外阅读为情境，给出四天的阅读页数，求日均阅读页数，要求结果为整数。",
    "中考数学｜单选题｜难度 1/5｜考点：三角形三边关系。给出四组正整数边长，判断哪组能构成三角形。",
    "中考数学｜解答题｜难度 2/5｜考点：整式化简求值。给出含平方差公式的整式，先化简，再代入一个负整数求值。"
]
def save(path,data):
    write(path,json.dumps(data,ensure_ascii=False,indent=2)+"\n")

def load():
    if not torch.cuda.is_available():raise RuntimeError("需要 CUDA")
    set_seed(SEED)
    print("Loading",torch.cuda.get_device_name(),flush=True)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(BASE,device_map={"":0},dtype=torch.bfloat16,
            quantization_config=config,local_files_only=True,attn_implementation="sdpa")
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    model.config.use_cache=False
    return model,tok

def prefix(tok,messages):
    return tok.apply_chat_template(messages,tokenize=True,enable_thinking=False,add_generation_prompt=True)

def dataset(tok,folder):
    path=ROOT/f"data/{folder}/{DATASET}.jsonl"
    examples=[]
    for line in path.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        m=row["messages"]
        prompt=prefix(tok,m[:-1])
        answer=tok.encode(m[-1]["content"],add_special_tokens=False)+[tok.eos_token_id]
        assert len(prompt)+len(answer)<=1024 and m[-1]["role"]=="assistant"
        examples.append((row["id"],torch.tensor([prompt+answer]),torch.tensor([[-100]*len(prompt)+answer])))
    return examples,hashlib.sha256(path.read_bytes()).hexdigest()

def loss(model,row):
    _,x,labels=row
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return model(input_ids=x.cuda(),labels=labels.cuda(),use_cache=False).loss

@torch.inference_mode()
def evaluate(model,rows):
    model.eval()
    values={r[0]:float(loss(model,r)) for r in rows}
    return dict(per_question=values,mean=sum(values.values())/len(rows))

@torch.inference_mode()
def generate(model,tok,prompt,limit):
    model.eval()
    ids=prefix(tok,[dict(role="system",content=SYSTEM),dict(role="user",content=prompt)])
    x=torch.tensor([ids],device="cuda")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
              max_new_tokens=limit,pad_token_id=tok.eos_token_id,use_cache=True,
              top_p=None,temperature=None,top_k=None)
    new=out[0,len(ids):].tolist()
    return dict(prompt=prompt,response=tok.decode(new,skip_special_tokens=True),
                tokens=len(new),stopped=new[-1] in (tok.eos_token_id,151643))

def train(base,tok):
    if (OUT/"adapter_model.safetensors").exists():
        raise FileExistsError("已存在试训权重，请为下一次实验设置单独的输出目录。")
    train_rows,train_sha=dataset(tok,"train")
    valid,val_sha=dataset(tok,"validation")
    assert {x[0] for x in valid}.isdisjoint(r[0] for r in train_rows)
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,target_modules=["q_proj","v_proj"],
                  task_type="CAUSAL_LM",bias="none")
    model=get_peft_model(base,cfg)
    model.print_trainable_parameters()
    info=dict(seed=SEED,base=f"Qwen/{BASE.name}",revision=REV,train_sha=train_sha,
              validation_sha=val_sha,device=torch.cuda.get_device_name(),train=len(train_rows),
              holdout=len(valid),max_length=max(r[1].shape[1] for r in train_rows+valid),
              epochs=3,lr=1e-4,gradient_accumulation=8,batch_size=1,steps=[],
              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print("Measuring baseline",flush=True)
    info["before"]=evaluate(model,valid)
    print(info["before"],flush=True)
    save(RUN/"metrics.json",info)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=info["lr"],weight_decay=0.01)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    accum=info["gradient_accumulation"]
    for epoch in range(info["epochs"]):
        model.train()
        random.Random(SEED+epoch).shuffle(train_rows)
        for start in range(0,len(train_rows),accum):
            batch=train_rows[start:start+accum]
            opt.zero_grad(set_to_none=True)
            value=0.
            for row in batch:
                l=loss(model,row)/len(batch)
                if not torch.isfinite(l):raise ArithmeticError(row[0])
                l.backward()
                value+=float(l.detach())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step=dict(epoch=epoch+1,n=len(batch),loss=value,grad_norm=float(norm))
            print(step,flush=True)
            info["steps"].append(step)
            save(RUN/"metrics.json",info)
    model.gradient_checkpointing_disable()
    info["after"]=evaluate(model,valid)
    info["peak_allocated_MiB"]=round(torch.cuda.max_memory_allocated()/2**20)
    print(info["after"],flush=True)
    save(RUN/"metrics.json",info)
    model.peft_config["default"].base_model_name_or_path=info["base"]
    model.save_pretrained(OUT,save_embedding_layers=False)
    write(OUT/"README.md",CARD.read_text(encoding="utf8"))
    print("Saved",OUT,flush=True)

def compare(model,tok):
    model=PeftModel.from_pretrained(model,OUT,is_trainable=False)
    held,_=dataset(tok,"validation")
    check=evaluate(model,held)
    result=dict(reloaded=check,examples=[])
    print("Reloaded",check,flush=True)
    for prompt in PROBES:
        with model.disable_adapter():
            old=generate(model,tok,prompt,320)
        new=generate(model,tok,prompt,320)
        print(old,new,flush=True)
        result["examples"].append(dict(base=old,adapter=new))
        save(RUN/"generations.json",result)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["train","compare","ask"])
    ap.add_argument("--prompt",default=PROBES[0])
    args=ap.parse_args()
    base,tok=load()
    if args.action=="train":train(base,tok)
    elif args.action=="compare":compare(base,tok)
    else:print(generate(PeftModel.from_pretrained(base,OUT),tok,args.prompt,640)["response"])
