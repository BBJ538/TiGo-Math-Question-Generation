"""Repeat the three TiGo parabola prompts locally with identical decoding."""
import argparse
import hashlib
import json
import time
import subprocess
import threading
import psutil
from pathlib import Path
import torch
import pilot as p
from peft import PeftModel

DEST=p.ROOT/"experiments/parabola_4b"
SMALL=p.ROOT/"models/adapters/TiGo-Math-ZK-v0.02"
LARGE=p.ROOT/"models/adapters/TiGo-Math-ZK-4B-v0.02"
LARGE_BASE=p.ROOT/"models/base/Qwen3-4B"
REVISION="1cfa9a7208912126459214e8b04321603b3df60c"
SHARDS=[
    "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
]
PROMPTS=[
    "中考数学｜解答题｜难度 4/5｜考点：二次函数、坐标几何、三角形面积。请设计一道原创综合题，设置两个递进小问。第一问求抛物线的解析式，第二问研究抛物线上动点构成的三角形面积的最大值。明确动点的取值范围，无需配图即可独立作答。给出两问的答案和简明解析。",
    "中考数学｜解答题｜难度 4/5｜考点：二次函数和三角形面积最值。只输出一道完整的题干和两个小问，不写答案和解析。请自行选定具体坐标：抛物线与 x 轴交于 A、B 两点，A 的横坐标是负整数，B 的横坐标是正整数，与 y 轴交于正半轴上的 C 点。题干给出 A、B、C 三个点的具体坐标，不给出抛物线解析式。点 P 在第一象限的抛物线上，横坐标在 0 与 B 的横坐标之间。（1）求抛物线的解析式；（2）求三角形 PBC 面积的最大值及此时点 P 的坐标。",
    "中考数学｜解答题｜难度 4/5｜考点：二次函数综合。请用以下背景编写一道有两个递进小问的数学题。题目开头请逐字写出：已知抛物线经过 A(-1,0)、B(3,0)、C(0,3) 三点，P 是该抛物线在第一象限内的一个动点。第一问求抛物线的解析式，第二问求△PBC面积的最大值及此时点P的坐标。"
]

def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def select_4b():
    for i,expected in enumerate(SHARDS,1):
        path=LARGE_BASE/f"model-{i:05d}-of-00003.safetensors"
        if digest(path)!=expected:raise RuntimeError(f"Unexpected model weights: {path}")
    p.BASE=LARGE_BASE
    p.REV=REVISION
    p.DATASET="hunan_v002"
    p.OUT=LARGE
    p.RUN=DEST/"training"
    p.CARD=p.ROOT/"configs/hunan/model-card-4b.md"

def monitor(stats,done):
    process=psutil.Process()
    while not done.is_set():
        try:
            vram=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits","-i","0"],timeout=5,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)).strip())
            stats["system_vram_peak_mib"]=max(stats.get("system_vram_peak_mib",0),vram)
        except (ValueError,OSError,subprocess.SubprocessError):pass
        stats["peak_working_set_mib"]=max(stats.get("peak_working_set_mib",0),round(process.memory_info().rss/2**20))
        stats["sample_count"]=stats.get("sample_count",0)+1
        done.wait(1)

def run(kind,output):
    if kind!="v002":select_4b()
    if kind=="train4b":
        prior=json.loads((p.ROOT/"experiments/hunan_v002/metrics.json").read_text())
        for folder in ("train","validation"):
            assert digest(p.ROOT/f"data/{folder}/hunan_v002.jsonl")==prior[folder+"_sha"]
        if (LARGE/"adapter_model.safetensors").exists():raise FileExistsError(LARGE)
    stats={}
    done=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stats,done),daemon=True)
    watcher.start()
    start=time.perf_counter()
    model,tok=p.load()
    adapter={"v002":SMALL,"tuned4b":LARGE}.get(kind)
    if adapter:
        model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
    assert {param.device.type for param in model.parameters()}=={"cuda"}
    torch.cuda.synchronize()
    stats["load_seconds"]=round(time.perf_counter()-start,2)
    print("Loaded",kind,stats,flush=True)
    result=dict(model=kind,base=p.BASE.name,revision=p.REV,adapter_sha=digest(adapter/"adapter_model.safetensors") if adapter else None,
                gpu=torch.cuda.get_device_name(),system=p.SYSTEM,limit=640,do_sample=False,
                thinking=False,quantization="NF4 double quantization + BF16 compute",outputs=[])
    if kind=="train4b":
        p.train(model,tok)
    else:
        for prompt in PROMPTS:
            start=time.perf_counter()
            out=p.generate(model,tok,prompt,640)
            torch.cuda.synchronize()
            out["seconds"]=round(time.perf_counter()-start,2)
            out["tokens_per_second"]=round(out["tokens"]/(time.perf_counter()-start),2)
            result["outputs"].append(out)
            print(out,flush=True)
            p.save(output,result)
    done.set()
    watcher.join()
    stats["torch_peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20)
    stats["torch_peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20)
    result["resource_use"]=stats
    print(stats,flush=True)
    p.save(output,result)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=["v002","base4b","train4b","tuned4b"])
    ap.add_argument("--output",type=Path)
    ap.add_argument("--prompt",help="Run a single prompt without rewriting the benchmark files.")
    args=ap.parse_args()
    if args.prompt:
        if args.kind=="train4b" or args.output:
            ap.error("--prompt is only for interactive inference without --output")
        if args.kind!="v002":
            select_4b()
        model,tok=p.load()
        if args.kind!="base4b":
            adapter=SMALL if args.kind=="v002" else LARGE
            model=PeftModel.from_pretrained(model,adapter,is_trainable=False)
        print(p.generate(model,tok,args.prompt,640)["response"])
        raise SystemExit(0)
    dest=args.output or DEST/f"{args.kind}.json"
    if dest.exists():raise FileExistsError(f"Use --output to store a new run: {dest}")
    run(args.kind,dest)
