"""Replay the original TiGo inputs with a local Ollama Qwen3 GGUF model."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.request import Request, build_opener, ProxyHandler

import jinja2

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'qwen3:8b-q4_K_M'
DEST = ROOT/'experiments/parabola_8b'
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def sample_vram():
    data = subprocess.check_output(['nvidia-smi', '-i', '0',
            '--query-gpu=memory.used,memory.total,name', '--format=csv,noheader,nounits'],
            creationflags=HIDDEN, timeout=6).decode().strip().split(', ')
    return int(data[0]), int(data[1]), data[2]


def monitor(stats, done):
    while not done.wait(.5):
        try:
            used, _, _ = sample_vram()
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
        stats['system_vram_peak_mib'] = max(stats['system_vram_peak_mib'], used)
        stats['samples'] += 1


def collect_stream(res):
    """Keep only the final answer. Measure approximate time before answer generation."""
    first = answer_start = None
    chunks = []
    separate = False
    for line in res:
        item = json.loads(line)
        if 'error' in item:
            raise RuntimeError(item['error'])
        now = time.perf_counter()
        text = item.get('response', '')
        if item.get('thinking'):
            separate = True
        if first is None and (text or separate):
            first = now
        if text:
            chunks.append(text)
            if answer_start is None and (separate or '</think>' in ''.join(chunks[-10:])):
                answer_start = now
                print('Answer started after', round(now - first, 2), 'seconds', flush=True)
        if item.get('done'):
            break
    if not item.get('done') or first is None:
        raise RuntimeError('Incomplete generation stream')
    raw = ''.join(chunks)
    if not separate and '<think>' not in raw:
        raise RuntimeError('No thinking segment detected')
    final = raw if separate else raw.partition('</think>')[2]
    item['response'] = final.strip()
    item['thinking_seconds'] = round((answer_start or now) - first, 3)
    item['thinking_detected'] = True
    return item


def run(file, port, server, limit, thinking=False):
    client = build_opener(ProxyHandler({}))

    def api(route, payload=None):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
        req = Request(f'http://127.0.0.1:{port}/api/{route}', data=body,
                      headers={'Content-Type': 'application/json'})
        with client.open(req, timeout=240) as res:
            return collect_stream(res) if payload and payload.get('stream') else json.load(res)

    for _ in range(60):
        if server.poll() is not None:
            raise RuntimeError('Temporary Ollama server exited')
        try:
            version = api('version')['version']
            break
        except OSError:
            time.sleep(.25)
    else:
        raise TimeoutError('Ollama unavailable')
    tag = next(m for m in api('tags')['models'] if m['name'].lower() == MODEL.lower())
    assert tag['details']['quantization_level'] == 'Q4_K_M'
    print(version, tag, flush=True)
    ref = read(ROOT/'experiments/parabola_4b/base4b.json')
    prompts = [o['prompt'] for o in ref['outputs']]
    assert len(prompts) == 3 and ref['limit'] == 640 and not (ref['thinking'] or ref['do_sample'])
    for name in ('v002','tuned4b'):
        old = read(ROOT/f'experiments/parabola_4b/{name}.json')
        assert all(old[k] == ref[k] for k in ('system','limit','thinking','do_sample'))
        assert prompts == [o['prompt'] for o in old['outputs']]
    config = read(ROOT/'models/base/Qwen3-4B/tokenizer_config.json')
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(config['chat_template'])
    start_vram, total, gpu = sample_vram()
    stats = dict(start_mib=start_vram, total_mib=total, system_vram_peak_mib=start_vram, samples=1)
    orig = read(DEST/'ollama8b.json') if (DEST/'ollama8b.json').exists() else None
    if orig:
        assert orig['digest'] == tag['digest'] and orig['system'] == ref['system']
        assert prompts == [o['prompt'] for o in orig['outputs']]
    opts = dict(num_ctx=max(4096, limit+512), num_predict=limit, temperature=0, top_k=1, repeat_penalty=1, seed=2023)
    record = dict(model=tag['name'], digest=tag['digest'], details=tag['details'], ollama=version,
                  gpu=gpu, system=ref['system'], limit=limit, thinking=thinking, do_sample=False,
                  options=opts, raw=True, resource_use=stats, outputs=[])
    done = threading.Event()
    thread = threading.Thread(target=monitor, args=(stats,done), daemon=True)
    thread.start()
    try:
        for prompt in prompts:
            messages = [dict(role='system', content=ref['system']), dict(role='user', content=prompt)]
            # Reuse the same prefix as Transformers. Avoid Ollama's additional /no_think text.
            rendered = template.render(messages=messages, enable_thinking=thinking, add_generation_prompt=True)
            assert rendered.endswith('<|im_start|>assistant\n' if thinking else '<think>\n\n</think>\n\n')
            print('Starting prompt',len(record['outputs'])+1,flush=True)
            request = dict(model=tag['name'], prompt=rendered, raw=True, stream=thinking,
                           options=opts, keep_alive='2m')
            if thinking:
                request['think'] = True
            start = time.perf_counter()
            out = api('generate', request)
            elapsed = time.perf_counter() - start
            assert out['done'] and (out['response'].strip() or out['done_reason']=='length')
            count = out['eval_count']
            assert 0 < count <= limit
            ps = api('ps')['models'][0]
            assert ps['digest'] == tag['digest']
            stats['ollama_size_bytes'] = ps['size']
            stats['ollama_vram_bytes'] = ps['size_vram']
            result = dict(prompt=prompt, response=out['response'], tokens=count,
                          stopped=out['done_reason']=='stop', done_reason=out['done_reason'],
                          seconds=round(elapsed,3), load_seconds=round(out['load_duration']/1e9,3),
                          prompt_tokens=out.get('prompt_eval_count'), eval_seconds=out['eval_duration']/1e9)
            if thinking:
                result.update(thinking_seconds=out['thinking_seconds'], thinking_detected=out['thinking_detected'])
            record['outputs'].append(result)
            file.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n',encoding='utf8')
            print({k:v for k,v in result.items() if k not in ('prompt','response')},stats,flush=True)
    finally:
        done.set()
        thread.join()
        if server.poll() is None and api('ps')['models']:
            api('generate',dict(model=tag['name'],keep_alive=0,stream=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--thinking',action='store_true')
    parser.add_argument('--limit', type=int, choices=(640,2048,7680,11776))
    args = parser.parse_args()
    args.limit = args.limit or (7680 if args.thinking else 640)
    name = {640:'ollama8b.json',2048:'ollama8b_long.json'}.get(args.limit,f'control_{args.limit}.json')
    file = args.output or DEST/(f'thinking_{args.limit}.json' if args.thinking else name)
    if file.exists():
        raise FileExistsError(f'Use --output for a new record: {file}')
    file.parent.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    env = dict(os.environ, OLLAMA_HOST=f'127.0.0.1:{port}', OLLAMA_NO_CLOUD='1', OLLAMA_NUM_PARALLEL='1')
    with file.with_suffix('.log').open('w',encoding='utf8') as log:
        proc = subprocess.Popen(['ollama','serve'],env=env,creationflags=HIDDEN,stdout=log,stderr=log)
        try:
            run(file, port, proc, args.limit, args.thinking)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
