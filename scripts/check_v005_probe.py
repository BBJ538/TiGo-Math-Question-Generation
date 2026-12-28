"""Read-only verification of the frozen v0.05 probe set.

Checks, in this order: file hashes, generator determinism, prompt schema,
topic/form balance, paired configurations, independent SymPy references,
refutability of the planted errors, and absence of overlap with v0.04 data.
No model is loaded and nothing is written.
"""
import argparse
import hashlib
import json
from collections import Counter

import gen_v005_probe as gen
import verify_math_v005 as vm

ROOT = gen.ROOT
OUT = gen.OUT
PSV = gen.CFG / 'topics.psv'
SYSTEM = gen.SYS


def load():
    probe = OUT / 'probe.jsonl'
    raw = probe.read_bytes()
    rows = [json.loads(l) for l in raw.decode('utf8').splitlines()]
    man = json.loads((OUT / 'probe_manifest.json').read_text('utf8'))
    return rows, man, raw


def files(rows, man, raw):
    assert hashlib.sha256(raw).hexdigest() == man['probe_sha'], 'probe.jsonl hash drift'
    assert hashlib.sha256(PSV.read_bytes()).hexdigest() == man['psv_sha'], 'topics.psv hash drift'
    assert hashlib.sha256(SYSTEM.encode()).hexdigest() == man['system_sha'], 'system prompt drift'
    assert (OUT / 'probe.jsonl').read_text('utf8').count('\n') == len(rows) == 24
    print('PASS: frozen hashes match probe.jsonl, topics.psv and the v0.04 system prompt')


def determinism(man, raw):
    payload, again = gen.build()
    assert payload.encode() == raw, 'generator is not deterministic or the file is stale'
    assert again['probe_sha'] == man['probe_sha']
    print('PASS: generator rebuilds byte-identical output from topics.psv')


def schema(rows, man):
    assert len({r['id'] for r in rows}) == 24
    assert Counter(r['topic'] for r in rows) == {k: 6 for k in vm.TOPICS}
    assert Counter(r['form'] for r in rows) == {k: 4 for k in vm.FORMS}
    assert man['topics'] == {k: 6 for k in vm.TOPICS} and man['forms'] == {k: 4 for k in vm.FORMS}
    assert all(r['split'] == 'probe' and r['provenance'] == 'synthetic_probe' for r in rows)
    assert all(r['seed'] == 2023 for r in rows)
    for r in rows:
        assert [m['role'] for m in r['messages']] == ['system', 'user'], r['id']
        assert r['messages'][0]['content'] == SYSTEM, r['id']
        assert r['messages'][1]['content'] == r['prompt'], r['id']
        assert r['prompt'].startswith('中考数学｜'), r['id']
        assert len(r['prompt']) < 1200, (r['id'], len(r['prompt']))
    assert len({r['prompt'] for r in rows}) == 24
    assert [i['prompt_sha256'] for i in man['items']] == [
        hashlib.sha256(r['prompt'].encode()).hexdigest() for r in rows]
    print('PASS: 24 probes, 4 topics x 6 forms, 4 items per form, prompts unique')


def configs(rows, man):
    per_topic = {}
    for r in rows:
        per_topic.setdefault(r['topic'], []).append(r)
    for topic, group in per_topic.items():
        by_form = {r['form']: r for r in group}
        assert by_form['repair']['config_id'] == by_form['audit']['config_id'], topic
        shared = by_form['repair']['config_id']
        others = [r['config_id'] for r in group if r['form'] not in ('repair', 'audit')]
        assert len(set(others)) == 4 and shared not in others, (topic, others)
    ids = [r['config_id'] for r in rows]
    assert len(set(ids)) == man['configs'] == 20
    print('PASS: 4 repair/audit pairs share a configuration, 16 others are independent (20 total)')


def references(rows, man):
    recs = {r['id']: r for r in gen.rows()}
    assert len(recs) == 24
    for row in rows:
        rec = recs[row['id']]
        assert (rec['topic'], rec['form'], rec['template'], rec['config_id']) == (
            row['topic'], row['form'], row['template'], row['config_id']), row['id']
        assert gen.finalize(rec, vm.reference(rec)) == row['expect'], row['id']
    print('PASS: every stored reference recomputes from topics.psv parameters')


def claims(rows):
    repaired = [r for r in rows if r['form'] == 'repair']
    audited = [r for r in rows if r['form'] == 'audit']
    assert len(repaired) == len(audited) == 4
    for r in repaired:
        assert r['expect'].get('claim_false') is True, r['id']
    for r in audited:
        assert r['expect'].get('statement_true') is True, r['id']
        assert 'claim_false' not in r['expect'], r['id']
    kinds = {r['expect']['kind'] for r in repaired}
    assert kinds == {'t1_claim', 't2_claim', 't3_ratio', 't4_claim'}, kinds
    # The planted error must be a different number from the true answer.
    for r in repaired:
        e = r['expect']
        pair = {'t1_claim': ('claim_s', 'smax'), 't2_claim': (None, None),
                't3_ratio': ('claim_AE', 'AE'), 't4_claim': ('claim_value', 'answer')}[e['kind']]
        if pair[0]:
            assert e[pair[0]] != e[pair[1]], r['id']
    print('PASS: 4 planted errors are refutable, 4 audit statements are true')


def stems(rows):
    for r in [x for x in rows if x['form'] == 'stem']:
        assert '只输出完整题干' in r['prompt'], r['id']
        assert '【答案】' not in r['prompt'] and '【解析】' not in r['prompt'], r['id']
    print('PASS: stem-only items forbid answers in the required output format')


def leakage(rows):
    seen = set()
    for name in ('train/hunan_v004.jsonl', 'validation/hunan_v004.jsonl'):
        path = ROOT / 'data' / name
        for line in path.read_text('utf8').splitlines():
            seen.add(json.loads(line)['messages'][1]['content'].strip())
    overlap = [r['id'] for r in rows if r['prompt'].strip() in seen]
    assert not overlap, overlap
    assert len(seen) >= 300, len(seen)
    print('PASS: no probe prompt duplicates a v0.04 training or validation prompt (%d rows)' % len(seen))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['files', 'data', 'all'], default='all')
    args = ap.parse_args()
    rows, man, raw = load()
    files(rows, man, raw)
    determinism(man, raw)
    schema(rows, man)
    configs(rows, man)
    references(rows, man)
    if args.stage != 'files':
        claims(rows)
        stems(rows)
        leakage(rows)
    print('PASS: v0.05 probe set is frozen, self-consistent and independent of v0.04 data')
