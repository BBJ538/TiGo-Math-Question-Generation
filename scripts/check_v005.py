"""Read-only verification of the v0.05 dataset.

Recomputes every family's reference with formulas written independently of
scripts/v005_data.py, checks the three-layer structure, split isolation, planted
errors, prompt isolation from v0.04/v0.05 probes, and the 1024-token budget with
the real Qwen3 tokenizer. No model weights are loaded.
"""
import argparse
import hashlib
import json
from collections import Counter

import sympy as sp
from tokenizers import Tokenizer

import v005_data as d

ROOT = d.ROOT
OUT = d.OUT
TOK_PATH = ROOT / 'models/base/Qwen3-8B-bnb-4bit/tokenizer.json'
TOKEN_LIMIT = 1024


def rows(path):
    return [json.loads(l) for l in path.read_text('utf8').splitlines()]


def num(v):
    return sp.nsimplify(sp.sympify(v))


def q(v):
    return d.q(v)


# ------------------------------------------------- independent reference formulas
def ref_parabola_chord(p):
    b = num(p['b'])
    return dict(smax=q(b ** 3 / 8), px=q(b / 2), py=q(b * (b + 2) / 4))


def ref_parabola_axis(p):
    b = num(p['b'])
    return dict(smax=q((b + 1) ** 3 / 8), px=q((b - 1) / 2), py=q((b + 1) ** 2 / 4))


def ref_parabola_interval(p):
    b, lo, hi, closed = num(p['b']), num(p['lo']), num(p['hi']), bool(p['closed'])

    def S(x):
        return b / 2 * abs(x * (b - x))

    grid = [lo + (hi - lo) * sp.Rational(i, 4000) for i in range(4001)]
    sup = max(S(x) for x in grid)
    vertex = b / 2
    if lo < vertex < hi or (closed and lo <= vertex <= hi):
        sup = S(vertex)
    if closed:
        sup = max(sup, S(lo), S(hi))
    attained = closed and (sup in (S(lo), S(hi)) or (lo < vertex < hi and sup == S(vertex)))
    attained = bool(attained or (lo < vertex < hi))
    return dict(sup=sp.nsimplify(sup), attained=attained, S=S)


def ref_fence(p):
    r1, r2, W = num(p['r1']), num(p['r2']), num(p['W'])
    L, S = 2 * (r1 + r2), 2 * r1 * r2
    roots = sorted(sp.solve(sp.Eq(d.X * (L - 2 * d.X), S), d.X))
    feas = [x for x in roots if 0 < L - 2 * x <= W]
    return dict(roots=[q(x) for x in roots], feasible=[q(x) for x in feas],
                parallels=[q(L - 2 * x) for x in roots])


def ref_price(p):
    p0, c, n0, k, T = (num(p[key]) for key in ('price', 'cost', 'demand', 'step', 'target'))
    s = sp.Symbol('s')
    expr = (p0 - s - c) * (n0 + k * s)
    roots = sorted(sp.solve(sp.Eq(expr, T), s))
    dv = sp.solve(sp.diff(expr, s), s)[0]
    return dict(roots=[q(r) for r in roots], prices=[q(p0 - r) for r in roots],
                vertex=q(dv), pmax=q(sp.expand(expr).subs(s, dv)))


def ref_similar(p):
    AB, AD, AC = num(p['AB']), num(p['AD']), num(p['AC'])
    return dict(AE=q(AD * AC / AB))


def ref_right(p):
    AC, BC = num(p['AC']), num(p['BC'])
    AB = sp.sqrt(AC ** 2 + BC ** 2)
    return dict(AB=q(AB), CD=q(AC * BC / AB), AD=q(AC ** 2 / AB), BD=q(BC ** 2 / AB))


def ref_prob(p):
    r, b = num(p['red']), num(p['blue'])
    n = r + b
    with_rep = (r ** 2 + b ** 2) / n ** 2
    without = (r * (r - 1) + b * (b - 1)) / (n * (n - 1))
    answer = with_rep if p['mode'] == 'with' else without
    return dict(answer=q(answer), other=q(without if p['mode'] == 'with' else with_rep))


def ref_stats(p):
    data = [num(v) for v in p['data']]
    m = num(p['mean'])
    n = len(data) + 1
    x = n * m - sum(data)
    var = sum((v - m) ** 2 for v in data + [x]) / n
    return dict(x=q(x), variance=q(var))


REF = dict(parabola_chord_area=ref_parabola_chord, parabola_axis_area=ref_parabola_axis,
           parabola_interval=ref_parabola_interval, fence_wall=ref_fence, price_profit=ref_price,
           similar_parallel=ref_similar, right_altitude=ref_right, prob_replace=ref_prob,
           stats_mean_var=ref_stats)


def check_math(bank):
    for b in bank:
        ref = REF[b['kind']](b['params'])
        if b['kind'] == 'parabola_interval':
            assert b['verify']['attained'] == ref['attained'], b['id']
            assert num(b['verify']['smax']) == ref['sup'], (b['id'], b['verify'], ref['sup'])
            continue
        for key, value in ref.items():
            if key in ('S',):
                continue
            assert b['verify'].get(key) == value, (b['id'], key, b['verify'].get(key), value)
        for key in ('smax', 'AE', 'CD', 'x', 'answer'):
            if key in ref:
                assert ref[key].lstrip('-') in b['answer'] or ref[key] in b['answer'], (b['id'], key)
    print(f'PASS: {len(bank)} parents recomputed with independent formulas')


def check_structure(bank, tasks, train, valid):
    assert len(bank) == 40 and len({b['id'] for b in bank}) == 40
    assert len({b['kind'] for b in bank}) == 9
    assert Counter(b['topic'] for b in bank) == {'T1': 22, 'T2': 5, 'T3': 7, 'T4': 6}
    assert len({b['family_id'] for b in bank}) == 40
    assert len(tasks) == 404
    expected_tasks = {k: 40 for k in d.TASK_TYPES} | {k: 22 for k in d.STEP_TYPES} | {'line': 16, 'raw': 16}
    assert Counter(t['task'] for t in tasks) == expected_tasks
    parents_train = {b['id'] for b in bank if b['split'] == 'train'}
    parents_valid = {b['id'] for b in bank if b['split'] == 'validation'}
    assert parents_train | parents_valid == {b['id'] for b in bank}
    assert not parents_train & parents_valid
    assert {t['family_id'] for t in train} == parents_train
    assert {t['family_id'] for t in valid} == parents_valid
    assert len(train) == 328 and len(valid) == 40
    assert all(t['split'] == 'train' for t in train) and all(t['split'] == 'validation' for t in valid)
    assert Counter(t['task'] for t in valid) == {'solve': 9, 'audit': 9, 'repair': 9, 'line': 2, 'raw': 2, 'height': 3, 'area': 3, 'chain': 3}
    for t in tasks:
        assert t['id'] == f"{t['parent']}-{t['task']}"
        assert [m['role'] for m in t['messages']] == ['system', 'user', 'assistant']
        assert t['messages'][0]['content'] == d.SYS
        assert all(m['content'].strip() for m in t['messages'])
    assert len({t['id'] for t in tasks}) == len(tasks)
    print('PASS: 40 parents, 9 families, 14 task types, train 328 / validation 40, no split leakage')


def check_targets(bank, tasks):
    by_id = {b['id']: b for b in bank}
    for t in tasks:
        b = by_id[t['parent']]
        answer = t['messages'][2]['content']
        if t['task'] == 'stem':
            assert answer == b['stem'] and '【答案】' not in answer
        elif t['task'] == 'repair':
            assert answer.startswith('【判断】错误') and '【修正】' in answer and '【复算】' in answer
            assert b['answer'] in answer
        elif t['task'] == 'audit':
            assert answer.startswith('【判断】正确') and b['basis'] in answer
        elif t['task'] == 'compose' or t['task'] == 'reverse':
            assert answer.startswith('【题目】') and b['answer'] in answer
        elif t['task'] == 'solve':
            assert answer.startswith('【答案】') and b['answer'] in answer
        elif t['task'] in d.STEP_TYPES:
            assert answer.strip(), t['id']
        else:
            raise AssertionError(t['task'])
    print('PASS: every target matches its paragraph format and carries the reference answer')


def check_planted(bank):
    import re
    for b in bank:
        wrong = b['wrong_solution'] + b['error']
        assert b['error'].strip() and b['basis'].strip()
        assert b['answer'] not in wrong
        assert b['stem'] not in b['wrong_solution']
        if b['kind'] in ('parabola_chord_area', 'parabola_axis_area', 'parabola_interval'):
            # 植入错误里声称的「最大值」必须与参考最大值不同，防止错解恰好正确。
            text = b['wrong_solution']
            claims = re.findall(r'最[大值]{2}(?:为)?\s*(-?\d+(?:/\d+)?)', text)
            if not claims:
                claims = re.findall(r'最[大值]{2}(?:为)?[^。；\n]{0,40}?=\s*(-?\d+(?:/\d+)?)', text)
            assert claims, (b['id'], '植入错误没有给出数值结论')
            ref = num(b['verify']['smax'])
            allow_equal = '不存在最大值' in b['answer']
            # attain 类错法的数值就是上确界，错在「取得」二字，由参考结论里的「不存在最大值」反驳
            assert allow_equal or all(sp.Rational(c) != ref for c in claims), (b['id'], claims, ref)
            if allow_equal:
                assert '取得最大值' in text and b['verify']['attained'] is False, b['id']
    print('PASS: every planted error names a concrete step and its value differs from the reference')


def check_steps(bank, tasks):
    by_parent = {}
    for t in tasks:
        by_parent.setdefault(t['parent'], {})[t['task']] = t['messages'][2]['content']
    t1 = [b for b in bank if b['kind'] in d.STEP_KINDS]
    assert len(t1) == 22
    for b in t1:
        steps = by_parent[b['id']]
        need = set(d.STEP_TYPES) if b['kind'] in d.LINE_KINDS else set(d.STEP_TYPES) - {'line', 'raw'}
        assert need <= set(steps), b['id']
        assert ('line' in steps) == (b['kind'] in d.LINE_KINDS), b['id']
        assert ('raw' in steps) == (b['kind'] in d.LINE_KINDS), b['id']
        if 'line' in steps:
            assert steps['line'].startswith('过 B') and b['line_expr'] in steps['line'], b['id']
        assert steps['chain'].count('【') == 4 and '【1】' in steps['chain'] and '【4】' in steps['chain'], b['id']
        assert 'x(' in steps['height'] or '纵坐标' in steps['height']
        assert steps['area'].startswith('S=')
        assert b['verify']['smax'] in steps['peak']
        assert steps['fix'].startswith('高应取') and b['wrong_height'] not in steps['fix']
        if b['verify'].get('attained', True):
            assert steps['verify'].endswith('成立。')
        else:
            assert '不存在最大值' in steps['verify'] and steps['verify'].endswith('不成立。')
    others = [b for b in bank if b['kind'] not in d.STEP_KINDS]
    for b in others:
        assert not set(d.STEP_TYPES) & set(by_parent[b['id']]), b['id']
    print('PASS: 22 T1 parents carry the full step chain (16 with line/raw, 6 without); the other 18 carry none')


def check_dupes(tasks):
    by_parent = {}
    for t in tasks:
        if t['task'] in ('stem', 'trim'):
            continue
        by_parent.setdefault(t['parent'], []).append(t['messages'][2]['content'])
    for pid, texts in by_parent.items():
        assert len(texts) == len(set(texts)), pid
    print('PASS: no two tasks of one parent share identical target text')


def check_tokens(train, valid):
    tok = Tokenizer.from_file(str(TOK_PATH))
    worst = (0, None)
    for name, group in (('train', train), ('validation', valid)):
        for r in group:
            n = sum(len(tok.encode(m['content']).ids) for m in r['messages']) + 3
            if n > worst[0]:
                worst = (n, r['id'])
            assert n <= TOKEN_LIMIT, (r['id'], n)
    print(f'PASS: every row fits {TOKEN_LIMIT} tokens with the real Qwen3 tokenizer (max {worst[0]} on {worst[1]})')


def check_isolation(tasks):
    probe = [json.loads(l)['prompt'] for l in (ROOT / 'data/v005/probe.jsonl').read_text('utf8').splitlines()]
    train_users = {t['messages'][1]['content'] for t in tasks}
    assert not set(probe) & train_users
    old = set()
    for name in ('train/hunan_v004.jsonl', 'validation/hunan_v004.jsonl'):
        old |= {json.loads(l)['messages'][1]['content'] for l in (ROOT / 'data' / name).read_text('utf8').splitlines()}
    assert not old & train_users
    print(f'PASS: no prompt overlap with the 24-probe set or the {len(old)} v0.04 rows')


def check_manifest(manifest):
    paths = {
        'bank_sha': OUT / 'bank.jsonl',
        'task_sha': OUT / 'tasks.jsonl',
        'train_sha': ROOT / 'data/train/hunan_v005.jsonl',
        'validation_sha': ROOT / 'data/validation/hunan_v005.jsonl',
        'instance_sha': ROOT / 'configs/v005/instances.psv',
        'system_sha': None,
    }
    for key, path in paths.items():
        if path is None:
            assert manifest[key] == hashlib.sha256(d.SYS.encode()).hexdigest()
            continue
        assert manifest[key] == hashlib.sha256(path.read_bytes()).hexdigest(), key
    assert manifest['bank'] == 40 and manifest['train'] == 328 and manifest['validation'] == 40
    print('PASS: manifest counts and SHA-256 match the files on disk')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['data', 'all'], default='all')
    args = ap.parse_args()
    bank = rows(OUT / 'bank.jsonl')
    tasks = rows(OUT / 'tasks.jsonl')
    train = rows(ROOT / 'data/train/hunan_v005.jsonl')
    valid = rows(ROOT / 'data/validation/hunan_v005.jsonl')
    manifest = json.loads((OUT / 'manifest.json').read_text('utf8'))
    check_manifest(manifest)
    check_structure(bank, tasks, train, valid)
    check_math(bank)
    check_targets(bank, tasks)
    check_steps(bank, tasks)
    check_dupes(tasks)
    check_planted(bank)
    if args.stage == 'all':
        check_tokens(train, valid)
        check_isolation(tasks)
    print('PASS: v0.05 dataset is consistent, reference-checked and isolated')
