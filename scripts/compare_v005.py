"""Matched 24-probe baseline for v0.05, isolated from the v0.04 output folders.

compare_v004.py reuses existing results when the destination, label and settings
match, so the v0.05 baseline must never write into experiments/hunan_v004/probes.
This entry reads the frozen prompt list from data/v005/probe.jsonl, verifies its
hash, and writes into experiments/hunan_v005/probes only.
"""
import argparse
import hashlib
import json

import compare_v003 as runner
from data_v004 import ROOT, SYS

DEST = ROOT / 'experiments/hunan_v005/probes'
PROBE = ROOT / 'data/v005/probe.jsonl'
MANIFEST = ROOT / 'data/v005/probe_manifest.json'
ADAPTERS = {
    'v004': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.04/TiGo-v0.04-f32.gguf',
    'v005': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.05/TiGo-v0.05-f32.gguf',
    'v006': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.06/TiGo-v0.06-f32.gguf',
    'v007': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.07/TiGo-v0.07-f32.gguf',
    'v008': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.08/TiGo-v0.08-f32.gguf',
    'v009': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.09/TiGo-v0.09-f32.gguf',
    'v010': ROOT / 'models/adapters/TiGo-Math-ZK-8B-v0.10/TiGo-v0.10-f32.gguf',
}
OPTIONS = dict(num_ctx=8192, num_predict=7680, temperature=0, top_k=1, repeat_penalty=1, seed=2023)


def probes(forms=None):
    raw = PROBE.read_bytes()
    man = json.loads(MANIFEST.read_text('utf8'))
    assert hashlib.sha256(raw).hexdigest() == man['probe_sha'], 'probe.jsonl is stale; run gen_v005_probe.py'
    rows = [json.loads(l) for l in raw.decode('utf8').splitlines()]
    if forms:
        rows = [r for r in rows if r['form'] in forms]
    assert rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=tuple(ADAPTERS), default='v004')
    ap.add_argument('--forms', help='Comma separated subset of compose,reverse,stem,solve,repair,audit')
    ap.add_argument('--prompt', help='单题试问：只跑这一条，不写入 24 条对照结果')
    ap.add_argument('--thinking', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='Print the prompt manifest and exit without loading a model')
    args = ap.parse_args()
    forms = tuple(f.strip() for f in args.forms.split(',')) if args.forms else None
    rows = probes(forms)
    mode = 'thinking' if args.thinking else 'normal'
    if args.dry_run:
        print('dest', DEST, '| group', args.group, '| mode', mode, '| probes', len(rows))
        for r in rows:
            print(r['id'], r['form'], r['config_id'], hashlib.sha256(r['prompt'].encode()).hexdigest()[:12])
        return
    adapter = ADAPTERS[args.group]
    assert adapter.is_file(), adapter
    assert OPTIONS['temperature'] == 0 and OPTIONS['seed'] == 2023
    runner.ADAPTER = adapter
    if args.prompt:
        runner.benchmark(True, DEST, args.prompt, args.thinking, label=args.group,
                         system=SYS, modes=(args.thinking,))
        return
    runner.benchmark(True, DEST, None, args.thinking, label=args.group, system=SYS,
                     modes=(args.thinking,), custom=[r['prompt'] for r in rows])


if __name__ == '__main__':
    main()
