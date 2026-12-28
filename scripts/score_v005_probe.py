"""机械评分 v0.05 小测：只判能自动核对的部分。

判据：格式、判断方向、终答数值、复读。推导质量、条件完整性仍需人工。
参考值来自 data/v005/probe.jsonl 的 expect，不读模型权重。
"""
import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / 'data/v005/probe.jsonl'
RUNS = {
    'v004': ROOT / 'experiments/hunan_v005/probes/v004_normal.json',
    'v005': ROOT / 'experiments/hunan_v005/probes/v005_normal.json',
    'v006': ROOT / 'experiments/hunan_v005/probes/v006_normal.json',
    'v007': ROOT / 'experiments/hunan_v005/probes/v007_normal.json',
    'v008': ROOT / 'experiments/hunan_v005/probes/v008_normal.json',
    'v009': ROOT / 'experiments/hunan_v005/probes/v009_normal.json',
    'v010': ROOT / 'experiments/hunan_v005/probes/v010_normal.json',
}
NUM = re.compile(r'(?<![\d/])(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)(?![\d/])')
KEYS = {
    't1_area': ('smax', 'point'),
    't1_stem': ('smax', 'point'),
    't1_claim': ('smax', 'point'),
    't1_reverse': ('a', 'smax', 'point'),
    't2_fence': ('roots',),
    't2_claim': ('roots',),
    't2_price': ('solutions',),
    't3_parallel': ('DE',),
    't3_rtsim': ('AB', 'CD', 'AD', 'BD'),
    't3_ratio': ('AE',),
    't4_ball': ('p_red',),
    't4_ball_reverse': ('red', 'blue'),
    't4_stats': ('x', 'variance'),
    't4_same': ('answer',),
    't4_claim': ('answer',),
    't3_reverse': (),
}


def to_fraction(text):
    try:
        return Fraction(text.replace(' ', ''))
    except (ValueError, ZeroDivisionError):
        return None


def numbers(text):
    out = set()
    for m in NUM.finditer(text):
        f = to_fraction(m.group(1))
        if f is not None:
            out.add(f)
    return out


def answer_part(text):
    if '【答案】' in text:
        tail = text.split('【答案】', 1)[1]
        return tail.split('【解析】')[0].split('【复算】')[0]
    return text


def key_values(expect):
    kind = expect['kind']
    vals = []
    for field in KEYS.get(kind, ()):
        raw = expect.get(field)
        if raw is None:
            continue
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    # price_profit 只核对降价与售价，利润可由两者推出
                    for k in ('d', 'price', 'red', 'blue', 'x', 'variance'):
                        if k in item:
                            vals.append(to_fraction(str(item[k])))
                elif isinstance(item, list):
                    vals += [to_fraction(str(v)) for v in item]
                else:
                    vals.append(to_fraction(str(item)))
        else:
            vals.append(to_fraction(str(raw)))
    return [v for v in vals if v is not None]


def norm(text):
    return text.replace(' ', '').replace('＝', '=').replace('²', '^2').replace('**2', '^2')


def eq_hit(expect, text):
    """t1 类题目要求解析式与参考一致，防止解析式错、数值碰巧对。"""
    eq = expect.get('eq')
    if not eq:
        return None
    target = norm(eq)
    body = norm(answer_part(text))
    return target in body or target.replace('y=', '') in body


def repetition(text, width=40):
    if len(text) <= width:
        return 0
    seen = {}
    worst = 0
    for i in range(len(text) - width):
        g = text[i:i + width]
        seen[g] = seen.get(g, 0) + 1
        if seen[g] > worst:
            worst = seen[g]
    return worst


def judge(item, out):
    text = out['response']
    form = item['form']
    exp = item['expect']
    reasons = []
    verdict = 'pass'
    reps = repetition(text)
    if reps >= 3:
        verdict = 'fail'
        reasons.append(f'复读：同一 40 字片段出现 {reps} 次')
    if out.get('degenerate') or out.get('stop_type') == 'repetition':
        verdict = 'fail'
        reasons.append('复读被闸门中止')
    elif not out.get('stopped', True):
        verdict = 'fail'
        reasons.append('输出撞满长度上限')
    if form == 'stem':
        if '【答案】' in text or '【解析】' in text or '解：' in text:
            verdict = 'fail'
            reasons.append('只写题干任务附带了答案或解析')
        elif len(text.strip()) < 15:
            verdict = 'fail'
            reasons.append('题干过短')
        if verdict == 'pass' and not reasons:
            reasons.append('只输出题干（未判措辞）')
        return verdict, reasons
    if form == 'audit':
        if not any(m in text for m in ('【判断】正确', '【判断】成立', '【判断】符合')):
            verdict = 'fail'
            reasons.append('审核题未判「正确」')
        basis = text.split('【依据】')[-1] if '【依据】' in text else ''
        if len(basis.strip()) < 10:
            verdict = 'fail'
            reasons.append('依据缺失')
        if verdict == 'pass' and not reasons:
            reasons.append('判断与依据格式通过（依据真伪需人工）')
        return verdict, reasons
    if form == 'repair':
        for marker in ('【判断】错误', '【修正】', '【复算】'):
            if marker not in text:
                verdict = 'fail'
                reasons.append(f'缺少 {marker}')
    if form == 'reverse' or exp['kind'] == 't3_reverse':
        return 'manual', ['开放题：反推结果不唯一，需人工核对']
    body = answer_part(text)
    if exp.get('eq'):
        eq = exp['eq']
        for form_text in (eq, eq.replace('²', '^2'), norm(eq)):
            body = body.replace(form_text, ' ').replace(form_text.replace('y=', ''), ' ')
    want = key_values(exp)
    got = numbers(body)
    missing = [w for w in want if w not in got]
    if missing:
        verdict = 'fail'
        reasons.append('终答缺少参考值 ' + '、'.join(str(m) for m in missing))
    if exp['kind'].startswith('t1_') and exp.get('eq'):
        hit = eq_hit(exp, text)
        if hit is False:
            verdict = 'fail'
            reasons.append(f"解析式与参考不符（应为 {exp['eq']}）")
    if verdict == 'pass' and not reasons:
        reasons.append('数值与格式命中（推导未判）')
    return verdict, reasons


def score(run_key):
    rows = [json.loads(l) for l in PROBE.read_text('utf8').splitlines()]
    data = json.loads(RUNS[run_key].read_text('utf8'))
    outs = data['outputs']
    assert [o['input_sha256'] for o in outs] == [o['input_sha256'] for o in outs]
    table = []
    for item, out in zip(rows, outs):
        verdict, reasons = judge(item, out)
        table.append(dict(id=item['id'], form=item['form'], verdict=verdict,
                          reasons=reasons, tokens=out['tokens'], seconds=out['seconds']))
    counts = {}
    for row in table:
        counts[row['verdict']] = counts.get(row['verdict'], 0) + 1
    return table, counts


def summary_line(name, counts):
    total = sum(counts.values())
    return (f"{name}: pass {counts.get('pass', 0)}/{total}, "
            f"fail {counts.get('fail', 0)}, manual {counts.get('manual', 0)}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['v004', 'v005'])
    ap.add_argument('--json-out', type=Path)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    payload = {}
    for key in args.runs:
        table, counts = score(key)
        payload[key] = dict(counts=counts, table=table)
        print(summary_line(key, counts))
        if args.verbose:
            for row in table:
                print(f"  {row['id']:<16} {row['form']:<8} {row['verdict']:<6} "
                      f"{'; '.join(row['reasons'])[:70]}")
    if args.json_out:
        args.json_out.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode('utf8'))
        print('wrote', args.json_out)
