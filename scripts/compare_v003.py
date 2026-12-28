"""Compare Qwen3-8B Q4_K_M with and without TiGo LoRA in Ollama's local llama-server."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import jinja2
import requests
from compare_8b import ROOT, HIDDEN, monitor, sample_vram, read

RUN=ROOT/'experiments/hunan_v003'
OLD=ROOT/'experiments/parabola_8b'
ADAPTER=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.03/TiGo-v0.03-f32.gguf'
SERVER=Path(shutil.which('ollama')).parent/'lib/ollama/llama-server.exe'
BLOB='a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f'
BASE=Path(os.environ['OLLAMA_MODELS'])/'blobs'/('sha256-'+BLOB)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def serve(port, tuned, log, api_key):
    cuda=SERVER.parent/'cuda_v13'
    env=dict(os.environ,GGML_BACKEND_PATH=str(cuda/'ggml-cuda.dll'),LLAMA_API_KEY=api_key,
             PATH=str(cuda)+os.pathsep+os.environ['PATH'])
    cmd=[str(SERVER),'--model',str(BASE),'--port',str(port),'--host','127.0.0.1',
         '--no-webui','--offline','-c','8192','-np','1','--no-jinja','--chat-template','chatml',
         '--load-mode','none','--flash-attn','auto','-b','512','-ub','512','--no-context-shift',
         '--fit','off','-ngl','99']
    if tuned:
        cmd+=['--lora',str(ADAPTER)]
    return subprocess.Popen(cmd,env=env,creationflags=HIDDEN,stdout=log,stderr=log)


def generate(client,url,prompt,opts,thinking):
    payload=dict(prompt=prompt,n_predict=opts['num_predict'],temperature=opts['temperature'],
                 top_k=opts['top_k'],seed=opts['seed'],repeat_penalty=opts['repeat_penalty'],
                 cache_prompt=False,stop=['<|im_end|>','<|im_start|>'],stream=True)
    start=time.perf_counter()
    first=answer=None
    text=''
    last=None
    last_packet=None
    checked=0
    repeat=False
    n_pieces=0
    WIDTH=40
    with client.post(url+'/completion',json=payload,timeout=(10,180),stream=True) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            packet=json.loads(line[5:])
            if 'error' in packet:
                raise RuntimeError(packet['error'])
            last_packet=packet
            now=time.perf_counter()
            piece=packet.get('content','')
            if piece and first is None:
                first=now
            if piece:
                n_pieces+=1
            text+=piece
            if thinking and answer is None and '</think>' in text:
                answer=now
                print('Final response begins after',round(answer-first,2),'s',flush=True)
            if packet.get('stop'):
                last=packet
                break
            # 复读闸：同一 40 字片段出现 3 次即停止，不再空跑到长度上限
            if len(text)-checked>=96:
                checked=len(text)
                norm=re.sub(r'\d+','#',text)
                tail=norm[-600:]
                worst=0
                for i in range(0,max(len(tail)-24,0),6):
                    c=norm.count(tail[i:i+24])
                    if c>worst:
                        worst=c
                if worst>=3:
                    repeat=True
                    last=last_packet
                    break
    elapsed=time.perf_counter()-start
    assert last is not None and first is not None
    # Save only final answers and timing, never intermediate scratch text.
    has_think='<think>' in text or '</think>' in text
    if has_think:
        text=text.partition('</think>')[2]
    assert '<think>' not in text and '</think>' not in text
    stats=last.get('timings') or {}
    reason='repetition' if repeat else last.get('stop_type','unknown')
    return dict(response=text.strip(),seconds=round(elapsed,3),tokens=stats.get('predicted_n',n_pieces),
                stopped=reason not in ('limit','length','repetition') and not last.get('truncated',False),
                stop_type=reason,prompt_tokens=stats.get('prompt_n',0),thinking_detected=has_think,
                degenerate=repeat,
                thinking_seconds=round((answer or now)-first,3) if has_think else 0,
                decoding_seconds=stats.get('predicted_ms',elapsed*1000)/1000)


def benchmark(tuned, dest, single=None, thinking=False, *, label=None, system=None, extra=(), modes=(False,True), custom=None):
    name=label or ('v003' if tuned else 'base')
    client=requests.Session()
    client.trust_env=False
    api_key=secrets.token_hex(24)
    client.headers['Authorization']='Bearer '+api_key
    assert digest(BASE)==BLOB
    template=jinja2.Environment(trim_blocks=True,lstrip_blocks=True).from_string(
        read(ROOT/'models/base/Qwen3-4B/tokenizer_config.json')['chat_template'])
    references=[read(OLD/f'{key}_7680.json') for key in ('control','thinking')]
    ref=references[0]
    prompts=[o['prompt'] for o in ref['outputs']]
    assert all(d['system']==ref['system'] and d['options']==ref['options']
               and [o['prompt'] for o in d['outputs']]==prompts for d in references)
    assert len(prompts)==3
    if system is not None:
        ref['system']=system
    prompts.extend(extra)
    if custom is not None:
        prompts=list(custom)
    assert ref['options']==dict(num_ctx=8192,num_predict=7680,temperature=0,top_k=1,repeat_penalty=1,seed=2023)
    used,total,gpu=sample_vram()
    stats=dict(start_mib=used,total_mib=total,system_vram_peak_mib=used,samples=0)
    stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stats,stop),daemon=True)
    dest.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    with (dest/(name+('.log' if single is None else '_ask.log'))).open('a',encoding='utf8') as log:
        proc=serve(port,tuned,log,api_key)
        watcher.start()
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f'Server exited: see {name}.log')
                try:
                    if client.get(url+'/health',timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError('Server load timed out')
            resp=client.get(url+'/lora-adapters',timeout=10)
            resp.raise_for_status()
            adapters=resp.json()
            print(name,'adapters',adapters,flush=True)
            assert len(adapters)==int(tuned)
            if tuned:
                assert float(adapters[0]['scale'])==1.0
            if single is not None:
                messages=[dict(role='system',content=ref['system']),dict(role='user',content=single)]
                rendered=template.render(messages=messages,enable_thinking=thinking,add_generation_prompt=True)
                out=generate(client,url,rendered,ref['options'],thinking)
                print(out['response'],flush=True)
                if not out['stopped']:
                    print('输出达到长度限制，答案可能不完整。',flush=True)
                return
            for think in modes:
                path=dest/(name+('_thinking' if think else '_normal')+'.json')
                info=dict(model=ref['model'],base_sha256=BLOB,adapter_sha256=digest(ADAPTER) if tuned else None,
                          lora_scale=1 if tuned else 0,gpu=gpu,system=ref['system'],thinking=think,options=ref['options'],
                          server_sha256=digest(SERVER),outputs=[])
                if path.exists():
                    prev=read(path)
                    assert all(prev[k]==v for k,v in info.items() if k!='outputs')
                    info['outputs']=prev['outputs']
                    assert [o['prompt'] for o in info['outputs']]==prompts[:len(info['outputs'])]
                for i in range(len(info['outputs']),len(prompts)):
                    print('Starting',name,'think',think,'question',i+1,flush=True)
                    messages=[dict(role='system',content=info['system']),dict(role='user',content=prompts[i])]
                    rendered=template.render(messages=messages,enable_thinking=think,add_generation_prompt=True)
                    assert rendered.endswith('<|im_start|>assistant\n' if think else '<think>\n\n</think>\n\n')
                    out=generate(client,url,rendered,info['options'],think)
                    print(
                        {k:v for k,v in out.items() if k!='response'},'peak',stats['system_vram_peak_mib'],flush=True)
                    out.update(prompt=prompts[i],input_sha256=hashlib.sha256(rendered.encode()).hexdigest())
                    info['outputs'].append(out)
                    info['session_resource_use']=stats.copy()
                    tmp=path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
                    tmp.replace(path)
        finally:
            proc.terminate()
            proc.wait(timeout=15)
            stop.set()
            watcher.join()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',choices=('base','v003','both'),default='both')
    parser.add_argument('--dest',type=Path,default=RUN/'probes')
    parser.add_argument('--prompt',help='One local question. Does not change benchmark outputs.')
    parser.add_argument('--thinking',action='store_true',help='Enable thinking with --prompt.')
    args=parser.parse_args()
    if args.thinking and not args.prompt:
        parser.error('--thinking requires --prompt. The full benchmark always runs both modes.')
    for key in ('v003','base'):
        if args.group in ('both',key):
            benchmark(key=='v003',args.dest,args.prompt,args.thinking)
