"""v0.05 数据构建：母题（bank）→ 候选任务（tasks）→ 训练/验证集。

数学部分一律用 SymPy 精确计算并在 builder 内断言；参考值不手写。
configs/v005/instances.psv 是唯一手写来源，其他文件都由本模块生成。
"""
import hashlib
import json
from pathlib import Path

import sympy as sp

from data_v004 import DATA, ROOT, SYS

CFG = ROOT / 'configs/v005'
OUT = DATA / 'v005'
X = sp.Symbol('x', real=True)
TOKEN_LIMIT = 1024

TASK_TYPES = ('compose', 'stem', 'solve', 'reverse', 'repair', 'audit')
STEP_TYPES = ('line', 'raw', 'height', 'area', 'peak', 'verify', 'fix', 'chain')
LINE_KINDS = ('parabola_chord_area', 'parabola_interval')
ALL_TYPES = TASK_TYPES + STEP_TYPES
STEP_KINDS = ('parabola_chord_area', 'parabola_axis_area', 'parabola_interval')
VALIDATION_TASKS = ('solve', 'audit', 'repair', 'line', 'raw', 'height', 'area', 'chain')


# --------------------------------------------------------------------- helpers
def q(v):
    v = sp.nsimplify(sp.sympify(v))
    if v.is_Integer:
        return str(int(v))
    r = sp.Rational(v)
    return str(r.p) if r.q == 1 else f'{r.p}/{r.q}'


def poly(expr):
    s = sp.sstr(sp.expand(expr)).replace('**2', '²').replace('*', '')
    s = s.replace(' + -', ' - ').replace(' + ', '+').replace(' - ', '-')
    return s


def pt(x, y):
    return f'({q(x)},{q(y)})'


def line_through(B, C):
    (bx, by), (cx, cy) = B, C
    m = sp.Rational(cy - by, cx - bx)
    b = sp.Rational(by) - m * sp.Rational(bx)
    return m, b


def interval_text(lo, hi, closed):
    if closed:
        return f'{q(lo)}≤x≤{q(hi)}'
    return f'{q(lo)}<x<{q(hi)}'


def parabola_abc(A, B, C):
    """y = a(x-Ax)(x-Bx) through C, with A,B on the x-axis."""
    ax, bx, cx = sp.Rational(A[0]), sp.Rational(B[0]), sp.Rational(C[0])
    a = sp.Rational(C[1]) / ((cx - ax) * (cx - bx))
    f = sp.expand(a * (X - ax) * (X - bx))
    for p in (A, B, C):
        assert sp.simplify(f.subs(X, p[0]) - p[1]) == 0
    return a, f


def area_pbc(f, B, C):
    det = sp.Matrix([[X, f, 1], [B[0], B[1], 1], [C[0], C[1], 1]]).det()
    return sp.simplify(sp.Abs(det) / 2)


# --------------------------------------------------------------------- F1 斜弦
def f1_area_chord(p):
    b = sp.Integer(p['b'])
    A, B, C = (-1, 0), (b, 0), (0, b)
    a, f = parabola_abc(A, B, C)
    assert a == -1
    smax = b ** 3 / 8
    px, py = b / 2, b * (b + 2) / 4
    m, c = line_through(B, C)
    assert (m, c) == (-1, b)
    vx = (b - 1) / 2
    fmax = (b + 1) ** 2 / 4
    swrong = b * fmax / 2
    assert sp.simplify(f.subs(X, vx) - fmax) == 0
    assert swrong != smax
    return dict(
        topic='T1', kind='parabola_chord_area', difficulty=p.get('difficulty', 3),
        requirement=('以经过 A(-1,0)、B({b},0)、C(0,{b}) 三点的抛物线为背景，'
                     '第一问求解析式，第二问求 △PBC 面积的最大值及点 P 的坐标。').format(b=b),
        stem=(f'抛物线经过 A(-1,0)、B({b},0)、C(0,{b}) 三点，点 P 是抛物线在第一象限内的一动点。\n'
              '（1）求这条抛物线的解析式；\n（2）求 △PBC 面积的最大值，并写出此时点 P 的坐标。'),
        answer=(f'（1）y={poly(f)}；（2）△PBC 面积的最大值为 {q(smax)}，'
                f'此时 P{pt(px, py)}。'),
        solution=(f'（1）设 y=a(x+1)(x-{b})，代入 C(0,{b}) 得 {b}=a·1·(-{b})，故 a=-1，'
                  f'y={poly(f)}。\n'
                  f'（2）直线 BC 的解析式为 y={poly(m * X + c)}。当 0<x<{b} 时 P(x,{poly(f)}) 在直线 BC 上方，'
                  f'P 到直线 BC 的竖直距离为 ({poly(f)})-({poly(m * X + c)})={poly(f - (m * X + c))}。\n'
                  f'以 BC 为底作竖直分割：S={q(b)}/2·x({b}-x)。\n'
                  f'当 x={q(b / 2)} 时 S 取得最大值 {q(smax)}，此时 P{pt(px, py)}。'),
        wrong=(f'（1）设 y=a(x+1)(x-{b})，代入 C(0,{b}) 得 a=-1，故 y={poly(f)}。\n'
               f'（2）P(x,{poly(f)})，以 BC 为底，高取 P 到 x 轴的距离，'
               f'所以 S=½·{b}·({poly(f)})。\n'
               f'当 x={q(vx)} 时 {poly(f)} 取得最大值 {q(fmax)}，故 S 的最大值为 {q(swrong)}，'
               f'此时 P{pt(vx, fmax)}。'),
        error='把 P 到 x 轴的距离当成 △PBC 的高，底 BC 是斜弦，高应是 P 到直线 BC 的竖直距离。',
        basis=f'BC 为斜弦，高为 x({b}-x)，S={b}/2·x({b}-x)，最大值 {q(smax)}。',
        verify=dict(a='-1', smax=q(smax), px=q(px), py=q(py), swrong=q(swrong)),
        line_expr=f'y={b}-x',
        line_text=f'过 B({b},0)、C(0,{b}) 的直线：设 y=kx+m，代入两点得 k=-1，m={b}，故 y={b}-x',
        raw_text=f'(-x²+{b-1}x+{b})-({b}-x)',
        height_text=f'P 的纵坐标减去直线 BC 的纵坐标：(-x²+{b-1}x+{b})-({b}-x)=x({b}-x)',
        height_prompt=f'已知直线 BC 为 y={b}-x，写出 P 到直线 BC 的竖直距离表达式',
        area_expr=f'S={b}/2·x({b}-x)', area_domain=f'0<x<{b}',
        wrong_height=f'S=½·{b}·({poly(f)})', wrong_height_text='把 P 的纵坐标当成 △PBC 的高',
        domain=f'(0,{b})', label='二次函数与三角形面积最值（斜弦 BC）')


# ---------------------------------------------------------------- F2 底边在轴上
def f2_area_axis(p):
    b = sp.Integer(p['b'])
    A, B, C = (-1, 0), (b, 0), (0, b)
    a, f = parabola_abc(A, B, C)
    base = b + 1
    smax = (b + 1) ** 3 / 8
    px, py = (b - 1) / 2, (b + 1) ** 2 / 4
    assert sp.simplify(f.subs(X, px) - py) == 0
    assert sp.simplify(base * py / 2 - smax) == 0
    swrong = base * b / 2
    assert swrong != smax
    return dict(
        topic='T1', kind='parabola_axis_area', difficulty=p.get('difficulty', 3),
        requirement=('以经过 A(-1,0)、B({b},0)、C(0,{b}) 三点的抛物线为背景，'
                     '第一问求解析式，第二问求 △PAB 面积的最大值及点 P 的坐标。').format(b=b),
        stem=(f'抛物线经过 A(-1,0)、B({b},0)、C(0,{b}) 三点，点 P 是抛物线上一动点，且 -1<x<{b}。\n'
              '（1）求这条抛物线的解析式；\n（2）求 △PAB 面积的最大值，并写出此时点 P 的坐标。'),
        answer=f'（1）y={poly(f)}；（2）△PAB 面积的最大值为 {q(smax)}，此时 P{pt(px, py)}。',
        solution=(f'（1）同抛物线过三点的设法，y={poly(f)}。\n'
                  f'（2）AB 在 x 轴上，|AB|={b}+1={q(base)}。当 -1<x<{b} 时 y>0，'
                  f'P 到 x 轴的距离就是 P 的纵坐标，S=½·{q(base)}·({poly(f)})。\n'
                  f'{poly(f)} 在 x={q(px)} 时取最大值 {q(py)}，故 S 的最大值为 ½·{q(base)}·{q(py)}={q(smax)}，'
                  f'此时 P{pt(px, py)}。'),
        wrong=(f'（1）y={poly(f)}。\n'
               f'（2）△PAB 以 AB 为底，|AB|={q(base)}，高取 C 到 x 轴的距离 {b}，'
               f'故 S 的最大值为 ½·{q(base)}·{b}={q(swrong)}，此时 P 的横坐标取 {q(b / 2)}。'),
        error='把 C 的纵坐标 {b} 当成 △PAB 的高，高应随 P 变化，取 P 的纵坐标。',
        basis=f'高是 P 的纵坐标，最大 {q(py)}，S=½·{q(base)}·{q(py)}={q(smax)}。',
        verify=dict(a='-1', smax=q(smax), px=q(px), py=q(py), swrong=q(swrong)),
        line_expr=None, line_text=None,
        height_prompt=f'已知 AB 在 x 轴上，写出 P 到 x 轴的竖直距离表达式',
        height_text=f'底边 AB 在 x 轴上，P 到 x 轴的距离就是 P 的纵坐标：{poly(f)}',
        area_expr=f'S=½·{q(base)}·({poly(f)})', area_domain=f'-1<x<{b}',
        wrong_height=f'S=½·{q(base)}·{b}', wrong_height_text=f'把 C 到 x 轴的距离 {b} 当成 △PAB 的高',
        domain=f'(-1,{b})', label='二次函数与三角形面积最值（底边 AB 在 x 轴上）')


# ------------------------------------------------------------------ F3 区间限制
def f3_interval(p):
    b = sp.Integer(p['b'])
    lo, hi = sp.Integer(p['lo']), sp.Integer(p['hi'])
    closed = bool(p['closed'])
    A, B, C = (-1, 0), (b, 0), (0, b)
    a, f = parabola_abc(A, B, C)
    S = area_pbc(f, B, C)
    vertex = b / 2
    cand = [(lo, closed), (hi, closed)]
    if lo < vertex < hi:
        cand.append((vertex, True))
    vals = [(v, sp.simplify(S.subs(X, v)), att) for v, att in cand]
    best = max(vals, key=lambda t: (t[1], t[2]))
    px, py, attained = best[0], sp.simplify(f.subs(X, best[0])), best[2]
    smax = best[1]
    assert smax > 0
    itext = interval_text(lo, hi, closed)
    if attained:
        answer = f'（2）△PBC 面积的最大值为 {q(smax)}，此时 P{pt(px, py)}。'
        tail = (f'在 {itext} 上比较端点和顶点：x={q(px)} 时 S={q(smax)} 最大，'
                f'此时 P{pt(px, py)}。')
    else:
        answer = (f'（2）△PBC 面积不存在最大值；S 的上确界为 {q(smax)}，'
                  f'当 x→{q(hi)} 时 S 无限接近该值但取不到。')
        tail = (f'x={q(vertex)} 处 S 取得最大值 {q(smax)}，但 {q(vertex)} 是开区间 {itext} 的端点，取不到；'
                f'区间内 S 单调递增，只能无限接近 {q(smax)}，故不存在最大值。')
    return dict(
        topic='T1', kind='parabola_interval', difficulty=p.get('difficulty', 4),
        requirement=('以经过 A(-1,0)、B({b},0)、C(0,{b}) 三点的抛物线为背景，'
                     '第一问求解析式，第二问求横坐标受限时 △PBC 面积的最大值，取不到时要说明理由。').format(b=b),
        stem=(f'抛物线经过 A(-1,0)、B({b},0)、C(0,{b}) 三点，点 P 是抛物线上一点，'
              f'且点 P 的横坐标 x 满足 {itext}。\n（1）求这条抛物线的解析式；\n'
              '（2）求 △PBC 面积的最大值；若不存在最大值，说明理由。'),
        answer=f'（1）y={poly(f)}；{answer}',
        solution=(f'（1）y={poly(f)}。\n'
                  f'（2）直线 BC 为 y={b}-x，P 到 BC 的竖直距离为 x({b}-x)，'
                  f'故 S={q(b)}/2·|x({b}-x)|。\n{tail}'),
        wrong=(f'（1）y={poly(f)}。\n'
               f'（2）S={q(b)}/2·x({b}-x)，其顶点横坐标为 {q(vertex)}，'
               f'故 S 的最大值为 {q(b ** 3 / 8)}，此时 P{pt(vertex, f.subs(X, vertex))}。'),
        error=('没有检查顶点横坐标 {q(vertex)} 是否在给定区间 ' + itext +
               ' 内，直接把全局最大值当成区间上的最大值。'),
        basis=f'顶点横坐标 {q(vertex)} 与区间 {itext} 的关系决定最值位置。',
        verify=dict(a='-1', smax=q(smax), px=q(px), py=q(py), attained=attained),
        line_expr=f'y={b}-x',
        line_text=f'过 B({b},0)、C(0,{b}) 的直线：设 y=kx+m，代入两点得 k=-1，m={b}，故 y={b}-x',
        raw_text=f'(-x²+{b-1}x+{b})-({b}-x)',
        height_text=f'P 的纵坐标减去直线 BC 的纵坐标：(-x²+{b-1}x+{b})-({b}-x)=x({b}-x)',
        height_prompt=f'已知直线 BC 为 y={b}-x，写出 P 到直线 BC 的竖直距离表达式',
        area_expr=f'S={b}/2·|x({b}-x)|', area_domain=itext,
        wrong_height=f'S={b}/2·x({b}-x)', wrong_height_text='漏掉绝对值，x 为负时面积会算成负值',
        domain=itext, label='二次函数在指定区间上的最值（含取不到的情形）')


# ------------------------------------------------------- T1 三种错法（可替换默认）
def f1_wrong(p, built):
    """斜弦面积：默认错法之外的两种。"""
    b = sp.Integer(p['b'])
    a, f = parabola_abc((-1, 0), (b, 0), (0, b))
    correct = sp.Rational(b ** 3, 8)
    sx = sp.Rational(b, 2)
    py = f.subs(X, sx)
    kind = p['wrong']
    if kind == 'half':
        val = sp.Rational(b ** 3, 4)
        assert val != correct
        return (f'（1）y={poly(f)}。\n（2）直线 BC 为 y={b}-x，P 到 BC 的竖直距离为 x({b}-x)，'
                f'S={b}·x({b}-x)。当 x={q(sx)} 时 S 的最大值为 {q(val)}，此时 P{pt(sx, py)}。',
                '面积公式漏掉系数 ½，结果正好是正确答案的两倍。')
    if kind == 'shift':
        vx = sp.Rational(b - 1, 2)
        val = sp.Rational(b, 2) * vx * (b - vx)
        assert val != correct
        return (f'（1）y={poly(f)}。\n（2）直线 BC 为 y={b}-x，S={b}/2·x({b}-x)，'
                f'对称轴为 x={q(vx)}，故 S 的最大值为 {q(val)}，此时 P{pt(vx, f.subs(X, vx))}。',
                '最值点的横坐标算错：S 的对称轴是 x=b/2，不是 (b−1)/2。')
    if kind == 'high':
        return built['wrong'], built['error']
    raise ValueError(kind)


def f2_wrong(p, built):
    """轴底面积：默认错法之外的两种。"""
    b = sp.Integer(p['b'])
    a, f = parabola_abc((-1, 0), (b, 0), (0, b))
    base = b + 1
    px = sp.Rational(b - 1, 2)
    py = f.subs(X, px)
    correct = base * py / 2
    kind = p['wrong']
    if kind == 'half':
        val = base * py
        assert val != correct
        return (f'（1）y={poly(f)}。\n（2）S={q(base)}·({poly(f)})，当 x={q(px)} 时 S 的最大值为 {q(val)}，'
                f'此时 P{pt(px, py)}。',
                '面积公式漏掉系数 ½。')
    if kind == 'vertex':
        vx = sp.Rational(b, 2)
        val = base * f.subs(X, vx) / 2
        assert val != correct
        return (f'（1）y={poly(f)}。\n（2）S=½·{q(base)}·({poly(f)})，当 x={q(vx)} 时 S 的最大值为 {q(val)}，'
                f'此时 P{pt(vx, f.subs(X, vx))}。',
                '最大值的横坐标取成 b/2，实际顶点在 (b−1)/2。')
    if kind == 'cheight':
        return built['wrong'], built['error']
    raise ValueError(kind)


def f3_wrong(p, built):
    """区间最值：默认错法之外的两种。"""
    b = sp.Integer(p['b'])
    lo, hi = sp.Integer(p['lo']), sp.Integer(p['hi'])
    closed = bool(p['closed'])
    a, f = parabola_abc((-1, 0), (b, 0), (0, b))
    S = area_pbc(f, (b, 0), (0, b))
    correct = sp.nsimplify(built['verify']['smax'])
    itext = interval_text(lo, hi, closed)
    kind = p['wrong']
    if kind == 'endpoint':
        best = max(((lo, sp.simplify(S.subs(X, lo))), (hi, sp.simplify(S.subs(X, hi)))),
                   key=lambda t: t[1])
        assert best[1] != correct, '端点恰好是最优，不能用 endpoint 错法'
        return (f'（2）S={q(b)}/2·|x({q(b)}-x)|，在 {itext} 上只比较端点：'
                f'x={q(best[0])} 时 S 取得最大值 {q(best[1])}。',
                '只比较了区间端点，漏掉区间内部的顶点。')
    if kind == 'global':
        vx = sp.Rational(b, 2)
        val = sp.simplify(S.subs(X, vx))
        assert val != correct
        return (f'（2）S={q(b)}/2·x({q(b)}-x)，其顶点横坐标为 {q(vx)}，'
                f'故 S 的最大值为 {q(val)}，此时 P{pt(vx, f.subs(X, vx))}。',
                '没有检查顶点横坐标是否落在给定区间 ' + itext + ' 内。')
    if kind == 'attain':
        assert built['verify']['attained'] is False, '线段取得到时不能用 attain 错法'
        val = sp.simplify(S.subs(X, hi))
        return (f'（2）S={q(b)}/2·x({q(b)}-x)，当 x={q(hi)} 时 S 取得最大值 {q(val)}，'
                f'此时 P{pt(hi, f.subs(X, hi))}。',
                f'开区间 {itext} 的端点取不到，只能说无限接近，不能称取得最大值。')
    raise ValueError(kind)


WRONG_VARIANTS = dict(parabola_chord_area=f1_wrong, parabola_axis_area=f2_wrong,
                      parabola_interval=f3_wrong)


# --------------------------------------------------------------------- F4 栅栏
def f4_fence(p):
    r1, r2, W = sp.Integer(p['r1']), sp.Integer(p['r2']), sp.Integer(p['W'])
    assert 0 < r1 < r2
    L, S = 2 * (r1 + r2), 2 * r1 * r2
    par1, par2 = L - 2 * r1, L - 2 * r2
    assert (par1, par2) == (2 * r2, 2 * r1)
    ok1, ok2 = par1 <= W, par2 <= W
    roots = (r1, r2)
    assert sp.solve(sp.Eq(X * (L - 2 * X), S), X) == [r1, r2] or \
        sorted(sp.solve(sp.Eq(X * (L - 2 * X), S), X)) == [r1, r2]
    if ok1 and ok2:
        pattern = 'both'
        step2 = (f'x={q(r1)} 时靠墙边长 {q(par1)} m，x={q(r2)} 时靠墙边长 {q(par2)} m，'
                 f'都不超过墙长 {q(W)} m，两种围法都符合。')
        answer = f'（1）x={q(r1)} 或 x={q(r2)}；\n（2）{step2}'
        error = f'漏掉一个根，只保留 x={q(r1)}，没有说明 x={q(r2)} 同样满足面积条件。'
        wrong_answer = f'x={q(r1)}，靠墙边长 {q(par1)} m，符合墙长限制。'
        basis = f'两根 {q(r1)}、{q(r2)} 对应的靠墙边长 {q(par1)}、{q(par2)} 都≤{q(W)}。'
    elif ok2 and not ok1:
        pattern = 'one'
        step2 = (f'x={q(r1)} 时靠墙边长 {q(par1)} m，超过墙长 {q(W)} m，不符合；'
                 f'x={q(r2)} 时靠墙边长 {q(par2)} m，不超过墙长，符合。故与墙垂直的一边长为 {q(r2)} m。')
        answer = f'（1）x={q(r1)} 或 x={q(r2)}；\n（2）{step2}'
        error = f'两根都保留，没有用墙长 {q(W)} m 检验靠墙边长 {q(par1)} m 已超过墙长。'
        wrong_answer = f'x={q(r1)} 或 x={q(r2)}，靠墙边长分别为 {q(par1)} m 和 {q(par2)} m，都符合题意。'
        basis = f'x={q(r1)} 时靠墙边长 {q(par1)}>{q(W)}，只有 x={q(r2)} 可行。'
    else:
        pattern = 'none'
        step2 = (f'x={q(r1)} 时靠墙边长 {q(par1)} m，x={q(r2)} 时靠墙边长 {q(par2)} m，'
                 f'都超过墙长 {q(W)} m，所以不存在符合墙长限制的围法。')
        answer = f'（1）x={q(r1)} 或 x={q(r2)}；\n（2）{step2}'
        error = f'没有检验墙长，强行取 x={q(r1)}，其靠墙边长 {q(par1)} m 已超过墙长 {q(W)} m。'
        wrong_answer = f'取 x={q(r1)}，靠墙边长 {q(par1)} m，符合题意。'
        basis = f'两根对应的靠墙边长 {q(par1)}、{q(par2)} 都>{q(W)}，无解。'
    return dict(
        topic='T2', kind='fence_wall', difficulty=p.get('difficulty', 3),
        requirement=(f'以“用 {q(L)} m 栅栏靠墙围矩形、墙长 {q(W)} m、面积 {q(S)} m²”为背景，'
                     '第一问求垂直边长的所有可能值，第二问检验墙长限制。'),
        stem=(f'用 {q(L)} m 长的栅栏靠墙围一块矩形菜地，墙长 {q(W)} m，'
              f'与墙垂直的一边长为 x m，菜地面积为 {q(S)} m²。\n'
              '（1）求 x 的所有可能取值；\n（2）判断这些取值是否符合墙长限制，并写出对应的靠墙边长。'),
        answer=answer,
        solution=(f'（1）与墙垂直的一边长 x m，则靠墙边长 ({q(L)}-2x) m，'
                  f'由 x({q(L)}-2x)={q(S)} 得 {q(L)}x-2x²={q(S)}，即 x²-{q(L // 2)}x+{q(S // 2)}=0，'
                  f'解得 x={q(r1)} 或 x={q(r2)}。\n（2）{step2}'),
        wrong=(f'（1）由 x({q(L)}-2x)={q(S)} 解得 x={q(r1)} 或 x={q(r2)}。\n'
               f'（2）{wrong_answer}'),
        error=error, basis=basis,
        verify=dict(roots=[q(r1), q(r2)], parallels=[q(par1), q(par2)],
                    feasible=[q(r) for r, ok in ((r1, ok1), (r2, ok2)) if ok], pattern=pattern),
        domain=f'0<x<{q(L // 2)}', label='一元二次方程的应用（栅栏靠墙与墙长限制）')


# --------------------------------------------------------------- F5 降价与利润
def f5_price(p):
    p0, c, n0, k, T = (sp.Integer(p[key]) for key in ('price', 'cost', 'demand', 'step', 'target'))
    m = p0 - c
    d = sp.Symbol('d', positive=True)
    expr = sp.expand((m - d) * (n0 + k * d))
    roots = sorted(sp.solve(sp.Eq(expr, T), d), key=lambda r: float(r))
    assert len(roots) == 2 and all(r.is_Integer for r in roots), roots
    d1, d2 = roots
    dv = sp.solve(sp.diff(expr, d), d)[0]
    pmax = sp.simplify(expr.subs(d, dv))
    prices = [p0 - d1, p0 - d2]
    assert all(pr > c for pr in prices)
    assert sp.simplify(expr.subs(d, d1)) == T
    return dict(
        topic='T2', kind='price_profit', difficulty=p.get('difficulty', 4),
        requirement=(f'以“进价 {c} 元、售价 {p0} 元时售 {n0} 件、每降 1 元多售 {k} 件”为背景，'
                     f'第一问求利润为 {T} 元时的降价，第二问求最大利润。'),
        stem=(f'某商品进价 {c} 元/件，售价 {p0} 元/件时每周可售出 {n0} 件；'
              f'售价每降低 1 元，每周多售出 {k} 件。设售价降低 d 元。\n'
              f'（1）求 d 为何值时每周利润为 {T} 元；\n（2）求每周利润的最大值及此时 d 的取值。'),
        answer=(f'（1）d={q(d1)} 或 d={q(d2)}，对应售价 {q(prices[0])} 元和 {q(prices[1])} 元；'
                f'（2）d={q(dv)} 时每周利润最大，最大值为 {q(pmax)} 元。'),
        solution=(f'（1）每件利润 ({p0}-d-{c}) 元，每周销量 ({n0}+{k}d) 件，'
                  f'利润 W=({p0}-d-{c})({n0}+{k}d)={poly(expr)}。\n'
                  f'令 W={T}：{poly(expr - T)}=0，解得 d={q(d1)} 或 d={q(d2)}，'
                  f'对应售价 {q(prices[0])} 元、{q(prices[1])} 元，都高于进价 {c} 元。\n'
                  f'（2）W={poly(expr)} 的图象开口向下，当 d={q(dv)} 时 W 最大，'
                  f'最大值为 {q(pmax)} 元。'),
        wrong=(f'（1）由 ({p0}-d)({n0}+{k}d)={T} 得 d={q(d1)} 或 d={q(d2)}，'
               f'所以售价应提高 {q(d1)} 元或 {q(d2)} 元。\n'
               f'（2）配方得最大利润 {q(pmax)} 元。'),
        error='利润应扣除进价，所列方程漏减成本；且 d 是降价，售价应为原价减 d 而不是加 d。',
        basis=f'利润 W=({p0}-d-{c})({n0}+{k}d)={poly(expr)}，两根 d={q(d1)}、{q(d2)}，顶点 d={q(dv)}。',
        verify=dict(roots=[q(d1), q(d2)], prices=[q(x) for x in prices], vertex=q(dv), pmax=q(pmax)),
        domain='d>0', label='一元二次方程的应用（降价与利润）')


# ----------------------------------------------------------------- F6 相似比例
def f6_similar(p):
    AB, AD, AC = sp.Integer(p['AB']), sp.Integer(p['AD']), sp.Integer(p['AC'])
    AE = AD * AC / AB
    assert AE.is_Integer, (AB, AD, AC, AE)
    wrong = AD * AB / AC
    assert wrong != AE
    return dict(
        topic='T3', kind='similar_parallel', difficulty=p.get('difficulty', 3),
        requirement=(f'以“DE∥BC、AB={AB}、AD={AD}、AC={AC}”为背景，'
                     '第一问证明 △ADE∽△ABC，第二问求 AE。'),
        stem=(f'在 △ABC 中，D 在边 AB 上，E 在边 AC 上，DE∥BC，'
              f'AB={AB}，AD={AD}，AC={AC}。\n（1）证明 △ADE∽△ABC；\n（2）求 AE 的长。'),
        answer=(f'（1）因为 DE∥BC，所以 ∠ADE=∠ABC，∠AED=∠ACB，故 △ADE∽△ABC；'
                f'（2）AE={q(AE)}。'),
        solution=(f'（1）因为 DE∥BC，所以 ∠ADE=∠ABC，∠AED=∠ACB，'
                  f'又 ∠A 公共，故 △ADE∽△ABC。\n'
                  f'（2）相似三角形对应边成比例：AD/AB=AE/AC，'
                  f'即 {AD}/{AB}=AE/{AC}，解得 AE={q(AE)}。'),
        wrong=(f'（1）因为 DE∥BC，所以 △ADE∽△ABC。\n'
               f'（2）由相似得 AD/AC=AE/AB，即 {AD}/{AC}=AE/{AB}，'
               f'解得 AE={AD}×{AB}÷{AC}={q(wrong)}。'),
        error='相似三角形的对应边写错：A 的对应边是 AD 与AB、AE 与 AC，'
              '写成 AD/AC=AE/AB 把对应关系颠倒了。',
        basis=f'DE∥BC 得 △ADE∽△ABC，AD/AB=AE/AC，AE={AD}×{AC}÷{AB}={q(AE)}。',
        verify=dict(AE=q(AE), wrong=q(wrong), ratio=q(AD / AB)),
        domain='0<AE<AC', label='相似三角形与对应边比例')


# --------------------------------------------------------------- F7 斜边上的高
def f7_right(p):
    AC, BC = sp.Integer(p['AC']), sp.Integer(p['BC'])
    AB = sp.sqrt(AC ** 2 + BC ** 2)
    assert AB.is_Integer
    CD = AC * BC / AB
    AD = AC ** 2 / AB
    BD = BC ** 2 / AB
    assert sp.simplify(AD + BD - AB) == 0 and sp.simplify(CD ** 2 - AD * BD) == 0
    wrong = AB / 2
    assert wrong != CD
    return dict(
        topic='T3', kind='right_altitude', difficulty=p.get('difficulty', 3),
        requirement=(f'以“Rt△ABC，∠ACB=90°，CD⊥AB，AC={AC}，BC={BC}”为背景，'
                     '第一问求 AB，第二问求 CD、AD、BD。'),
        stem=(f'在 Rt△ABC 中，∠ACB=90°，CD⊥AB，垂足为 D，AC={AC}，BC={BC}。\n'
              '（1）求 AB 的长；\n（2）求 CD、AD、BD 的长。'),
        answer=f'（1）AB={q(AB)}；（2）CD={q(CD)}，AD={q(AD)}，BD={q(BD)}。',
        solution=(f'（1）由勾股定理 AB=√(AC²+BC²)=√({AC}²+{BC}²)={q(AB)}。\n'
                  f'（2）由面积关系 ½·AC·BC=½·AB·CD 得 CD={AC}×{BC}÷{q(AB)}={q(CD)}；\n'
                  f'由射影定理 AD=AC²/AB={AC}²÷{q(AB)}={q(AD)}，BD=BC²/AB={BC}²÷{q(AB)}={q(BD)}，'
                  f'且 AD+BD={q(AD)}+{q(BD)}={q(AB)}=AB，检验成立。'),
        wrong=(f'（1）AB={q(AB)}。\n'
               f'（2）CD 是斜边上的高，取 AB 的一半，CD={q(AB)}÷2={q(wrong)}；'
               f'AD={q(AD)}，BD={q(BD)}。'),
        error=f'斜边上的高不等于斜边的一半，只有 AB 是直径（直角三角形斜边中线）时才相等；'
              f'CD 应由面积法 {AC}×{BC}÷{q(AB)} 求得。',
        basis=f'面积法 CD=AC·BC/AB={q(CD)}，射影定理 AD={q(AD)}，BD={q(BD)}。',
        verify=dict(AB=q(AB), CD=q(CD), AD=q(AD), BD=q(BD), wrong=q(wrong)),
        domain='AC,BC>0', label='直角三角形斜边上的高（射影定理）')


# --------------------------------------------------------------- F8 有放回/不放回
def f8_prob(p):
    r, b = sp.Integer(p['red']), sp.Integer(p['blue'])
    n = r + b
    assert 0 < r and 0 < b
    with_rep = (r ** 2 + b ** 2) / n ** 2
    without = (r * (r - 1) + b * (b - 1)) / (n * (n - 1))
    mode = p['mode']
    assert mode in ('with', 'without')
    answer = with_rep if mode == 'with' else without
    other = without if mode == 'with' else with_rep
    assert answer != other
    how = '每次取出一球后放回并摇匀，' if mode == 'with' else '每次取出一球后不放回，'
    mode_name = '有放回' if mode == 'with' else '不放回'
    if mode == 'with':
        detail = (f'两次都取红球：{r}/{n}×{r}/{n}={q(r ** 2)}/{q(n ** 2)}；'
                  f'两次都取蓝球：{b}/{n}×{b}/{n}={q(b ** 2)}/{q(n ** 2)}。')
        wrong_detail = (f'第一次取红球 {r}/{n}，第二次剩 {r - 1} 红，取红球 {q(r - 1)}/{q(n - 1)}；'
                        f'第一次取蓝球 {b}/{n}，第二次 {q(b - 1)}/{q(n - 1)}。')
    else:
        detail = (f'两次都取红球：{r}/{n}×{q(r - 1)}/{q(n - 1)}={q(r * (r - 1))}/{q(n * (n - 1))}；'
                  f'两次都取蓝球：{b}/{n}×{q(b - 1)}/{q(n - 1)}={q(b * (b - 1))}/{q(n * (n - 1))}。')
        wrong_detail = (f'两次都取红球 {r}/{n}×{r}/{n}，两次都取蓝球 {b}/{n}×{b}/{n}。')
    return dict(
        topic='T4', kind='prob_replace', difficulty=p.get('difficulty', 3),
        requirement=(f'以“{r} 红 {b} 蓝、{mode_name}连取两次”为背景，求两次同色的概率。'),
        stem=(f'袋中装有 {r} 个红球和 {b} 个蓝球，除颜色外完全相同。{how}连取两次，'
              '求两次取到同色球的概率。'),
        answer=f'两次取到同色球的概率为 {q(answer)}。',
        solution=(f'{mode_name}取球，分两类：{detail}\n'
                  f'故两次同色的概率为 {q(answer)}。'),
        wrong=(f'两次同色即两次都红或两次都蓝，{wrong_detail}\n'
               f'所以两次同色的概率为 {q(other)}。'),
        error=f'题目是{mode_name}取球，解答按{"不放回" if mode == "with" else "有放回"}计算，取错了样本空间。',
        basis=f'{mode_name}：{q(answer)}。',
        verify=dict(answer=q(answer), other=q(other), mode=mode),
        domain=f'{r}+{b}={n}', label='概率（有放回与不放回的区别）')


# --------------------------------------------------------------- F9 平均数与方差
def f9_stats(p):
    data = [sp.Integer(v) for v in p['data']]
    m = sp.Integer(p['mean'])
    n = len(data) + 1
    xv = n * m - sum(data)
    full = data + [xv]
    assert sum(full) == n * m
    var = sum((v - m) ** 2 for v in full) / n
    wrong = sum((v - m) ** 2 for v in full)
    assert wrong != var
    listed = '，'.join(str(v) for v in data)
    return dict(
        topic='T4', kind='stats_mean_var', difficulty=p.get('difficulty', 3),
        requirement=(f'以“数据 {listed}，x，平均数为 {m}”为背景，第一问求 x，第二问求方差。'),
        stem=f'数据 {listed}，x 的平均数为 {m}。\n（1）求 x 的值；\n（2）求这组数据的方差。',
        answer=f'（1）x={q(xv)}；（2）方差为 {q(var)}。',
        solution=(f'（1）由平均数定义 {listed.replace("，", "+")}+x={n}×{m}={q(n * m)}，'
                  f'故 x={q(n * m)}-{sum(data)}={q(xv)}。\n'
                  f'（2）这组数据为 {listed}，{q(xv)}，与平均数 {m} 的差分别为 '
                  f'{"、".join(q(v - m) for v in full)}，平方和为 '
                  f'{"+".join(q((v - m) ** 2) for v in full)}={q(wrong)}，'
                  f'方差为 {q(wrong)}÷{n}={q(var)}。'),
        wrong=(f'（1）x={q(xv)}。\n'
               f'（2）平方和为 {q(wrong)}，所以方差为 {q(wrong)}。'),
        error='方差是各偏差平方的平均数，最后要除以数据个数；解答漏掉了除以 5 这一步。',
        basis=f'x={q(xv)}，平方和 {q(wrong)}，方差 {q(wrong)}/{n}={q(var)}。',
        verify=dict(x=q(xv), variance=q(var), squares=q(wrong)),
        domain='5 个数据', label='统计（平均数与方差）')


BUILDERS = dict(
    parabola_chord_area=f1_area_chord,
    parabola_axis_area=f2_area_axis,
    parabola_interval=f3_interval,
    fence_wall=f4_fence,
    price_profit=f5_price,
    similar_parallel=f6_similar,
    right_altitude=f7_right,
    prob_replace=f8_prob,
    stats_mean_var=f9_stats,
)


# --------------------------------------------------------------- bank 与任务派生
def instances():
    rows = []
    for n, line in enumerate((CFG / 'instances.psv').read_text('utf8').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        cells = [c.strip() for c in line.split('|')]
        assert len(cells) == 7, (n, len(cells), line[:40])
        iid, kind, topic, label, difficulty, split, params = cells
        assert kind in BUILDERS, (n, kind)
        rows.append(dict(id=iid, kind=kind, topic=topic, label=label, difficulty=int(difficulty),
                         split=split, params=json.loads(params)))
    return rows


def bank():
    rows = []
    for rec in instances():
        built = BUILDERS[rec['kind']](rec['params'])
        assert built['kind'] == rec['kind']
        assert built['topic'] == rec['topic']
        if rec['params'].get('wrong') and rec['kind'] in WRONG_VARIANTS:
            built['wrong'], built['error'] = WRONG_VARIANTS[rec['kind']](rec['params'], built)
        assert built['answer'] not in built['wrong'], (rec['id'], '植入错误与参考结论重复')
        stem = built['stem']
        assert '如图' not in stem and '见解析' not in stem
        rows.append(dict(
            id=rec['id'], family_id=rec['id'], kind=rec['kind'], label=rec['label'],
            topic=rec['topic'], type='解答题', difficulty=rec['difficulty'],
            split=rec['split'], provenance='synthetic_family', source='construct_v005.py',
            params=rec['params'], domain=built['domain'], requirement=built['requirement'],
            stem=stem, answer=built['answer'], solution=built['solution'],
            error=built['error'], basis=built['basis'],
            wrong_solution=built['wrong'], verify=built['verify'], subject='数学', stage='初中',
            height_text=built.get('height_text'), area_expr=built.get('area_expr'),
            line_expr=built.get('line_expr'), line_text=built.get('line_text'), raw_text=built.get('raw_text'),
            height_prompt=built.get('height_prompt'),
            area_domain=built.get('area_domain'), wrong_height=built.get('wrong_height'),
            wrong_height_text=built.get('wrong_height_text')))
    return rows


def brief(b):
    return f"中考数学｜{b['type']}｜难度 {b['difficulty']}/5｜考点：{b['label']}。"


def tasks(b):
    head = brief(b)
    stem, answer, solution = b['stem'], b['answer'], b['solution']
    full = f'【题目】\n{stem}\n【答案】\n{answer}\n【解析】\n{solution}'
    yield 'compose', head + '按下面的要求命制一道完整试题，写清已知、所求与题型，' \
                            '并给出可直接检验的答案和初中解法，依次用【题目】【答案】【解析】输出。\n' \
                            '命题要求：' + b['requirement'], full
    yield 'stem', head + '只输出完整题干，不写答案、解析或提示。\n命题要求：' + b['requirement'], stem
    yield 'solve', head + '独立解答下列试题，写出【答案】和初中解法依据，不复述题干。\n试题：\n' + stem, \
        f'【答案】\n{answer}\n【解析】\n{solution}'
    yield 'reverse', head + '按下面的目标结果反推命制一道试题，题干中不得直接写出待求结果，' \
                            '只给出【题目】和【答案】，不写解析。\n目标答案：' + answer, \
        f'【题目】\n{stem}\n【答案】\n{answer}'
    yield 'repair', head + '核查下列解答，指出具体的错误类型和出错的那一步，给出修正结论并复算，' \
                           '按【判断】【错误】【修正】【复算】输出。\n题干：\n' + stem + \
        '\n所给解答：\n' + b['wrong_solution'], \
        f'【判断】错误\n【错误】{b["error"]}\n【修正】{answer}\n【复算】{solution}'
    yield 'audit', head + '核对下列题目与解答是否符合题意，成立则说明依据，不成立则指出问题，' \
                          '按【判断】【依据】输出。\n题干：\n' + stem + '\n所给解答：\n' + solution, \
        f'【判断】正确\n【依据】{b["basis"]}'


def step_tasks(b):
    """把 T1 面积题拆成可单独核对的小步，并加一条「只改高」的最小修复。"""
    if b['kind'] not in STEP_KINDS:
        return []
    head = brief(b)
    e = b['verify']
    smax, px, py = e['smax'], e['px'], e['py']
    axis = b['kind'] == 'parabola_axis_area'
    target = 'x 轴' if axis else '直线 BC'
    base = 'AB' if axis else 'BC'
    height = b['height_text']
    short = height.split('：')[-1]
    area = b['area_expr'] + '（' + b['area_domain'] + '）'
    attained = e.get('attained', True)
    out = []
    if b['kind'] in LINE_KINDS:
        out.append(('line',
                    head + '先只做一件事：写出过 B、C 两点的直线解析式，并写出代入过程，'
                           '不要接着求高、面积或最值。\n题干：\n' + b['stem'],
                    b['line_text'] + '。'))
        out.append(('raw',
                    head + f'已知直线 BC 为 {b["line_expr"]}，把 P 的纵坐标与直线 BC 的纵坐标相减，'
                           '写出未化简的式子，不要化简、不要算面积。\n题干：\n' + b['stem'],
                    b['raw_text'] + '。'))
    out.append(('height',
                head + (b.get('height_prompt') or f'写出点 P 到 {target} 的距离表达式（沿竖直方向取）')
                       + '，不要接着求面积或最值。\n题干：\n' + b['stem'],
                height + '。'))
    out.append(('area',
                head + f'上一步已得高为 {short}，以 {base} 为底写出 △PBC 面积 S(x) 的表达式并注明定义域，'
                       '不要求最值。\n题干：\n' + b['stem'],
                area))
    if attained:
        peak = f'x={px} 时 S 取得最大值 {smax}，此时 P({px},{py})。'
    else:
        peak = f'S 在 {b["area_domain"]} 上不存在最大值；上确界为 {smax}，由区间端点逼近而取不到。'
    out.append(('peak',
                head + f'已知面积表达式 {b["area_expr"]}，求它在 {b["area_domain"]} 上的最大值'
                       '（取不到就说明并给出上确界），不重写前面的推导。\n题干：\n' + b['stem'],
                peak))
    if attained:
        claim = f'△PBC 面积的最大值为 {smax}，此时 P({px},{py})。'
        verdict = (f'（1）P 在抛物线上：把 x={px} 代入解析式得 y={py}，与所给纵坐标一致；'
                   f'（2）底为 {base}，高取 {short}，代入得 S={smax}；'
                   f'（3）面积式 {b["area_expr"]} 与该结论一致。结论：成立。')
    else:
        claim = f'△PBC 面积的最大值为 {smax}，在 x={px} 处取得。'
        verdict = (f'（1）数值代入与解析式一致；但（2）区间 {b["area_domain"]} 不含端点，'
                   f'S 只能无限接近 {smax}，不存在最大值。结论：不成立。')
    out.append(('verify',
                head + '所给终答：' + claim + ' 请把结论代回题面逐项验算'
                       '（点是否在抛物线上、底与高是否用对、面积是否与表达式一致），最后判定「成立」或「不成立」。'
                       '\n题干：\n' + b['stem'],
                verdict))
    out.append(('fix',
                head + f'所给解答在求高这一步出错：{b["wrong_height_text"]}，写成 {b["wrong_height"]}。'
                       '只改正高的表达式和面积式，其余步骤不动。\n题干：\n' + b['stem'],
                f'高应取 {short}；面积式应为 {area}。'))
    seg1 = (f'【1】直线 BC：{b["line_expr"]}' if b['kind'] in LINE_KINDS
            else '【1】底边 AB 在 x 轴上，不需要另求斜线')
    out.append(('chain',
                head + '按四段依次作答，每段用【1】【2】【3】【4】标记，不要跳段：'
                       '【1】直线（或底边所在直线）；【2】P 到该直线的竖直距离；【3】△PBC 面积式与定义域；'
                       '【4】最值与点 P 坐标（取不到要说明）。\n题干：\n' + b['stem'],
                '\n'.join([seg1, f'【2】高：{short}', f'【3】面积：{area}', f'【4】{peak}'])))
    return out


def task_rows(b):
    out = []
    for task, user, assistant in list(tasks(b)) + step_tasks(b):
        out.append(dict(
            id=f"{b['id']}-{task}", family_id=b['family_id'], parent=b['id'], task=task,
            split=b['split'], provenance=b['provenance'], topic=b['topic'], kind=b['kind'],
            label=b['label'], difficulty=b['difficulty'],
            messages=[dict(role='system', content=SYS), dict(role='user', content=user),
                      dict(role='assistant', content=assistant)]))
    return out


def build():
    bank_rows = bank()
    train, valid, rejected = [], [], []
    for b in bank_rows:
        rows = task_rows(b)
        for r in rows:
            if b['split'] == 'validation' and r['task'] not in VALIDATION_TASKS:
                continue
            assert all(m['content'].strip() for m in r['messages'])
            if len(r['messages'][2]['content']) > 4000:
                rejected.append(dict(id=r['id'], reason='answer too long'))
                continue
            (train if b['split'] == 'train' else valid).append(r)
    train.sort(key=lambda r: r['id'])
    valid.sort(key=lambda r: r['id'])
    manifest = dict(
        bank=len(bank_rows), train=len(train), validation=len(valid), rejected=len(rejected),
        families=len({b['kind'] for b in bank_rows}),
        parents=len({b['family_id'] for b in bank_rows}),
        parents_train=len({r['family_id'] for r in train}),
        parents_validation=len({r['family_id'] for r in valid}),
        tasks={t: sum(1 for r in train if r['task'] == t) for t in ALL_TYPES},
        tasks_validation={t: sum(1 for r in valid if r['task'] == t) for t in VALIDATION_TASKS},
        topics={t: sum(1 for b in bank_rows if b['topic'] == t) for t in ('T1', 'T2', 'T3', 'T4')},
        levels={str(d): sum(1 for b in bank_rows if b['difficulty'] == d) for d in range(1, 6)},
        system=SYS)
    return bank_rows, train, valid, rejected, manifest


def dump(rows):
    return ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in rows)


def write_all():
    bank_rows, train, valid, rejected, manifest = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (DATA / 'train').mkdir(exist_ok=True)
    (DATA / 'validation').mkdir(exist_ok=True)
    files = {
        OUT / 'bank.jsonl': dump(bank_rows),
        OUT / 'tasks.jsonl': dump([r for b in bank_rows for r in task_rows(b)]),
        OUT / 'rejected.jsonl': dump(rejected),
        DATA / 'train/hunan_v005.jsonl': dump(train),
        DATA / 'validation/hunan_v005.jsonl': dump(valid),
    }
    for path, text in files.items():
        path.write_bytes(text.encode('utf8'))
    manifest.update(
        bank_sha=hashlib.sha256(files[OUT / 'bank.jsonl'].encode()).hexdigest(),
        task_sha=hashlib.sha256(files[OUT / 'tasks.jsonl'].encode()).hexdigest(),
        train_sha=hashlib.sha256(files[DATA / 'train/hunan_v005.jsonl'].encode()).hexdigest(),
        validation_sha=hashlib.sha256(files[DATA / 'validation/hunan_v005.jsonl'].encode()).hexdigest(),
        instance_sha=hashlib.sha256((CFG / 'instances.psv').read_bytes()).hexdigest(),
        system_sha=hashlib.sha256(SYS.encode()).hexdigest())
    (OUT / 'manifest.json').write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf8'))
    return bank_rows, train, valid, rejected, manifest
