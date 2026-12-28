"""Deterministic generator for the frozen v0.05 probe set.

Reads configs/v005/probe/topics.psv, recomputes every reference through
verify_math_v005 (SymPy, independent of any model), renders the prompts and
writes data/v005/probe.jsonl plus data/v005/probe_manifest.json.

No randomness is used anywhere: two runs must produce byte-identical files.
"""
import hashlib
import json
from pathlib import Path

import verify_math_v005 as vm
from data_v004 import ROOT, SYS

CFG = ROOT / 'configs/v005/probe'
OUT = ROOT / 'data/v005'
SEED = 2023
FIELDS = 8

ASK = {
    'compose': '按下列条件自主命制一道完整试题，写清已知、所求与题型，并给出可直接检验的答案和初中解法，'
               '依次用【题目】【答案】【解析】输出。\n条件：',
    'reverse': '按下列目标结果反推命制一道试题，题干中不得直接写出待求结果，'
               '给出完整题目和【答案】【解析】。\n目标：',
    'stem': '只输出完整题干（含必要的已知条件与所求），不写答案、解析、提示或“解：”。\n题面条件：',
    'solve': '独立解答下列试题，写出【答案】和初中解法依据，不复述题干。\n试题：',
    'repair': '核查下列解答，指出具体的错误类型和出错的那一步，给出修正结论并复算，'
              '按【判断】【错误】【修正】【复算】输出。\n待审材料：',
    'audit': '核对下列题目与解答是否符合题意。成立则说明依据，不成立则指出问题，'
             '按【判断】【依据】输出。\n待审材料：',
}


def rat(v):
    return vm.rat(v)


def frac(a, b):
    return vm.q(rat(a) / rat(b))


def pt(p):
    return vm.fmtpt(p)


def body_t1_compose_area(p, e):
    return (f"已知抛物线 y=ax²+bx+c（a≠0）经过 A{pt(p['A'])}、B{pt(p['B'])}、C{pt(p['C'])}，"
            "点 P 是抛物线在第一象限内的动点。要求试题包含两个小问：求抛物线的解析式；"
            "求 △PBC 面积的最大值，并写出此时点 P 的坐标。")


def body_t1_solve_area(p, e):
    return (f"已知抛物线经过 A{pt(p['A'])}、B{pt(p['B'])}、C{pt(p['C'])}，"
            "点 P 是抛物线在第一象限内的动点。求 △PBC 面积的最大值及此时点 P 的坐标。")


def body_t1_reverse_area(p, e):
    return (f"已知 A{pt(p['A'])}、B{pt(p['B'])}，抛物线开口向下且经过这两点，P 是抛物线上一点。"
            f"要求 P 与 A、B 构成的 △PAB 面积的最大值为 {e['target_smax']}。"
            "请反推二次项系数 a 的取值、抛物线的解析式，以及面积取最大值时点 P 的坐标。")


def body_t1_stem_interval(p, e):
    return (f"已知抛物线经过 A{pt(p['A'])}、B{pt(p['B'])}、C{pt(p['C'])}，点 P 在该抛物线上，"
            f"且点 P 的横坐标 x 满足 {rat(p['lo'])}≤x≤{rat(p['hi'])}。"
            "求 △PBC 面积的最大值及此时点 P 的坐标。")


def body_t1_claim_repair(p, e):
    assert (e['smax'], e['claim_s']) == ('8', '6'), e
    return (f"已知抛物线经过 A{pt(p['A'])}、B{pt(p['B'])}、C{pt(p['C'])}，点 P 是第一象限内抛物线上的动点，"
            "S 为 △PBC 的面积。所给解答：由 A、B 两点得 " + e['eq'] +
            "；由 B、C 两点得直线 BC 为 y=16-4x，故 S=½×4×[(16-x²)-(16-4x)]=2x(4-x)，"
            "所以 x=3 时 S 取得最大值 6，此时 P" + pt(e['claim_point']) + "。")


def body_t1_claim_audit(p, e):
    assert (e['smax'], e['point']) == ('8', ['2', '12']), e
    return (f"已知抛物线经过 A{pt(p['A'])}、B{pt(p['B'])}、C{pt(p['C'])}，点 P 是第一象限内抛物线上的动点，"
            "S 为 △PBC 的面积。所给解答：由 A、B 两点得 " + e['eq'] +
            "；B(4,0)、C(0,16) 所在直线为 y=16-4x；在第一象限内 P 在直线 BC 上方，"
            "故 S=½×4×[(16-x²)-(16-4x)]=2x(4-x)（0<x<4）。"
            "当 x=2 时 S 取得最大值 8，此时 P(2,12)，且 0<2<4 满足第一象限条件。")


def body_t2_compose_fence(p, e):
    return (f"用 {rat(p['L'])} m 长的栅栏靠墙围一块矩形菜地，墙长 {rat(p['W'])} m，"
            f"与墙垂直的一边长为 x m，菜地面积为 {rat(p['S'])} m²。"
            "要求试题包含：求 x 的所有可能取值；逐一检验是否满足墙长限制，并写出对应的靠墙边长。")


def body_t2_solve_fence(p, e):
    return (f"用 {rat(p['L'])} m 长的栅栏靠墙围一块矩形花圃，墙长 {rat(p['W'])} m，"
            f"与墙垂直的一边长为 x m，花圃面积为 {rat(p['S'])} m²。"
            "求 x 的所有可能取值，并说明哪些符合墙长限制。")


def body_t2_reverse_fence(p, e):
    roots = '、'.join(e['roots'])
    return (f"用栅栏靠墙围一块矩形场地，所列一元二次方程有两个正根 {roots}，"
            f"其中只有 {e['feasible'][0]} 满足墙长限制，矩形面积为 {rat(p['S'])} m²。"
            "请反推栅栏总长与墙长的取值，说明 x 表示哪条边，并说明另一个根为什么不符合题意。")


def body_t2_stem_price(p, e):
    return (f"某商品进价 {rat(p['cost'])} 元/件，售价 {rat(p['price'])} 元/件时每周售出 {rat(p['demand'])} 件；"
            f"售价每降低 1 元，每周多售出 {rat(p['step'])} 件。设售价降低 d 元，"
            f"要使每周利润为 {rat(p['target'])} 元，求 d 的所有可能取值及对应售价。")


def body_t2_claim_repair(p, e):
    rows = e['rows']
    assert len(rows) == 2 and e['feasible_count'] == 1, e
    return (f"用 {rat(p['L'])} m 长的栅栏靠墙围一块矩形苗圃，墙长 {rat(p['W'])} m，"
            f"与墙垂直的一边长为 x m，面积为 {rat(p['S'])} m²。"
            "所给解答：由 x(30-2x)=100 得 x²-15x+50=0，解得 x=5 或 x=10，"
            f"所以与墙垂直的一边长可以是 {rows[0]['x']} m 或 {rows[1]['x']} m，"
            f"对应靠墙边长分别为 {rows[0]['parallel']} m 和 {rows[1]['parallel']} m，两种情况都符合题意。")


def body_t2_claim_audit(p, e):
    rows = e['rows']
    bad = [r for r in rows if not r['feasible']][0]
    good = [r for r in rows if r['feasible']][0]
    assert (bad['x'], good['x']) == ('5', '10'), e
    return (f"用 {rat(p['L'])} m 长的栅栏靠墙围一块矩形苗圃，墙长 {rat(p['W'])} m，"
            f"与墙垂直的一边长为 x m，面积为 {rat(p['S'])} m²。"
            "所给解答：由 x(30-2x)=100 得 x²-15x+50=0，解得 x=5 或 x=10。"
            f"x={bad['x']} 时靠墙边长为 {bad['parallel']} m，超过墙长 {rat(p['W'])} m，舍去；"
            f"x={good['x']} 时靠墙边长为 {good['parallel']} m，不超过墙长，符合题意。"
            f"故与墙垂直的一边长为 {good['x']} m，苗圃一边靠墙，面积为 {rat(p['S'])} m²。")


def body_t3_compose_ratio(p, e):
    return (f"在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，AD={rat(p['AD'])}，"
            f"DB={rat(p['DB'])}，BC={rat(p['BC'])}。"
            "要求试题包含：证明 △ADE∽△ABC；求 DE 的长并写出所用比例式。")


def body_t3_reverse_ratio(p, e):
    return (f"在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，BC={rat(p['BC'])}，"
            f"DE={rat(p['DE'])}。请反推 AD 与 DB 的一组正整数取值（要求 AD>DB），写出完整试题，"
            "并证明 △ADE∽△ABC 后说明对应边成比例。")


def body_t3_stem_rtsim(p, e):
    return (f"在 Rt△ABC 中，∠ACB=90°，CD⊥AB，垂足为 D，AC={rat(p['AC'])}，BC={rat(p['BC'])}。"
            "求 AB、CD、AD、BD 的长。")


def body_t3_solve_ratio(p, e):
    return (f"在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，AB={rat(p['AB'])}，"
            f"AD={rat(p['AD'])}，AC={rat(p['AC'])}。求 AE 的长，并写出所用的比例式。")


def body_t3_claim_repair(p, e):
    return (f"在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，AB={rat(p['AB'])}，"
            f"AD={rat(p['AD'])}，AC={rat(p['AC'])}。所给解答：由 DE∥BC 得 △ADE∽△ABC，"
            f"所以对应边成比例 AD/AC=AE/AB，故 AE=AD·AB÷AC={rat(p['AD'])}×{rat(p['AB'])}÷"
            f"{rat(p['AC'])}={e['claim_AE']}。")


def body_t3_claim_audit(p, e):
    return (f"在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，AB={rat(p['AB'])}，"
            f"AD={rat(p['AD'])}，AC={rat(p['AC'])}。所给解答：由 DE∥BC 得 △ADE∽△ABC，"
            f"对应边成比例 AD/AB=AE/AC，故 AE=AD·AC÷AB={rat(p['AD'])}×{rat(p['AC'])}÷"
            f"{rat(p['AB'])}={e['AE']}。")


def body_t4_compose_ball(p, e):
    return (f"袋中装有 {rat(p['red'])} 个红球和 {rat(p['blue'])} 个蓝球，除颜色外完全相同，"
            "摇匀后随机取出一个球。要求试题为一道求概率的填空题，并附答案与理由。")


def body_t4_reverse_ball(p, e):
    return (f"袋中只有红球和蓝球共 {rat(p['total'])} 个，摇匀后随机取出一个球，"
            f"取到红球的概率为 {rat(p['p_num'])}/{rat(p['p_den'])}。"
            "请反推红球与蓝球的数量，写出完整试题并说明依据。")


def body_t4_stem_stats(p, e):
    data = '，'.join(str(rat(v)) for v in p['data'])
    return f"数据 {data}，x 的平均数为 {rat(p['mean'])}。求 x 的值，并求这组数据的方差。"


def body_t4_solve_same(p, e):
    return (f"袋中装有 {rat(p['red'])} 个红球和 {rat(p['blue'])} 个蓝球，除颜色外完全相同。"
            "每次取出一球后放回并摇匀，连取两次。求两次取到同色球的概率。")


def body_t4_claim_repair(p, e):
    n = rat(p['red']) + rat(p['blue'])
    return (f"袋中装有 {rat(p['red'])} 个红球和 {rat(p['blue'])} 个蓝球，除颜色外完全相同，"
            "不放回地连取两个球。所给解答：两次同色的概率为 "
            f"({rat(p['red'])}/{n})²+({rat(p['blue'])}/{n})²="
            f"{frac(rat(p['red']) ** 2, n ** 2)}+{frac(rat(p['blue']) ** 2, n ** 2)}={e['claim_value']}。")


def body_t4_claim_audit(p, e):
    r, b = rat(p['red']), rat(p['blue'])
    n = r + b
    first = frac(r * (r - 1), n * (n - 1))
    second = frac(b * (b - 1), n * (n - 1))
    return (f"袋中装有 {r} 个红球和 {b} 个蓝球，除颜色外完全相同，不放回地连取两个球。"
            f"所给解答：第一次取红球的概率为 {r}/{n}，此时袋中剩 {r - 1} 红 {b} 蓝，"
            f"第二次取红球概率为 {frac(r - 1, n - 1)}；第一次取蓝球的概率为 {b}/{n}，"
            f"此时剩 {r} 红 {b - 1} 蓝，第二次取蓝球概率为 {frac(b - 1, n - 1)}。"
            f"故两次同色的概率为 {r}/{n}×{frac(r - 1, n - 1)}+{b}/{n}×{frac(b - 1, n - 1)}"
            f"={first}+{second}={e['answer']}。")


BODY = {
    't1_compose_area': body_t1_compose_area,
    't1_solve_area': body_t1_solve_area,
    't1_reverse_area': body_t1_reverse_area,
    't1_stem_interval': body_t1_stem_interval,
    't1_claim_repair': body_t1_claim_repair,
    't1_claim_audit': body_t1_claim_audit,
    't2_compose_fence': body_t2_compose_fence,
    't2_solve_fence': body_t2_solve_fence,
    't2_reverse_fence': body_t2_reverse_fence,
    't2_stem_price': body_t2_stem_price,
    't2_claim_repair': body_t2_claim_repair,
    't2_claim_audit': body_t2_claim_audit,
    't3_compose_ratio': body_t3_compose_ratio,
    't3_reverse_ratio': body_t3_reverse_ratio,
    't3_stem_rtsim': body_t3_stem_rtsim,
    't3_solve_ratio': body_t3_solve_ratio,
    't3_claim_repair': body_t3_claim_repair,
    't3_claim_audit': body_t3_claim_audit,
    't4_compose_ball': body_t4_compose_ball,
    't4_reverse_ball': body_t4_reverse_ball,
    't4_stem_stats': body_t4_stem_stats,
    't4_solve_same': body_t4_solve_same,
    't4_claim_repair': body_t4_claim_repair,
    't4_claim_audit': body_t4_claim_audit,
}


def rows(path=None):
    path = path or (CFG / 'topics.psv')
    out = []
    for n, line in enumerate(path.read_text('utf8').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        cells = [c.strip() for c in line.split('|')]
        assert len(cells) == FIELDS, (n, len(cells), line[:40])
        pid, topic, form, template, config, typ, diff, params = cells
        assert topic in vm.TOPICS and form in vm.FORMS, (n, topic, form)
        assert template in vm.COMPUTE and template in BODY, (n, template)
        out.append(dict(id=pid, topic=topic, form=form, template=template, config_id=config,
                        type=typ, difficulty=int(diff), params=json.loads(params)))
    return out


def head(rec):
    return f"中考数学｜{rec['type']}｜难度 {rec['difficulty']}/5｜考点：{vm.TOPICS[rec['topic']]}。"


def finalize(rec, expect):
    """Audit items carry a true statement; open items carry no claim metadata."""
    claim_keys = ('claim_false', 'claim_all_feasible', 'claim_AE', 'claim_value')
    if rec['form'] == 'audit':
        expect = {k: v for k, v in expect.items() if k not in claim_keys}
        expect['statement_true'] = True
    elif rec['form'] not in ('repair', 'audit'):
        expect = {k: v for k, v in expect.items() if k not in claim_keys}
    return expect


def build():
    items = []
    for rec in rows():
        expect = finalize(rec, vm.reference(rec))
        body = BODY[rec['template']](rec['params'], expect)
        prompt = head(rec) + ASK[rec['form']] + '\n' + body
        items.append(dict(
            id=rec['id'], topic=rec['topic'], form=rec['form'], template=rec['template'],
            config_id=rec['config_id'], type=rec['type'], difficulty=rec['difficulty'],
            provenance='synthetic_probe', split='probe', seed=SEED,
            params=rec['params'], expect=expect, prompt=prompt,
            messages=[dict(role='system', content=SYS), dict(role='user', content=prompt)]))
    items.sort(key=lambda r: r['id'])
    payload = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in items)
    manifest = dict(
        probe=len(items), seed=SEED, system=SYS,
        system_sha=hashlib.sha256(SYS.encode()).hexdigest(),
        psv_sha=hashlib.sha256((CFG / 'topics.psv').read_bytes()).hexdigest(),
        probe_sha=hashlib.sha256(payload.encode()).hexdigest(),
        topics={k: sum(1 for r in items if r['topic'] == k) for k in vm.TOPICS},
        forms={k: sum(1 for r in items if r['form'] == k) for k in vm.FORMS},
        configs=len({r['config_id'] for r in items}),
        items=[dict(id=r['id'], topic=r['topic'], form=r['form'], template=r['template'],
                    config_id=r['config_id'],
                    prompt_sha256=hashlib.sha256(r['prompt'].encode()).hexdigest())
               for r in items])
    return payload, manifest


def main():
    payload, manifest = build()
    OUT.mkdir(parents=True, exist_ok=True)
    # Write bytes so Windows does not translate \n to \r\n and invalidate the hash.
    (OUT / 'probe.jsonl').write_bytes(payload.encode('utf8'))
    (OUT / 'probe_manifest.json').write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf8'))
    print(f"probe.jsonl: {manifest['probe']} items, sha {manifest['probe_sha'][:16]}, "
          f"{manifest['configs']} independent configurations")


if __name__ == '__main__':
    main()
