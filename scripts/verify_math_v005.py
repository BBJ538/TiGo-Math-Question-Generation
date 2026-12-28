"""Independent SymPy recomputation for the frozen v0.05 probe set.

Every reference value is derived from the parameters stored in
configs/v005/probe/topics.psv. Nothing here reads model output. The checker
(scripts/check_v005_probe.py) re-runs this module and compares the result with
the values written into data/v005/probe.jsonl.
"""
import sympy as sp

X = sp.Symbol('x', real=True)
TOPICS = {'T1': '二次函数与坐标几何', 'T2': '一元二次方程与应用',
          'T3': '相似与全等', 'T4': '概率与统计'}
FORMS = ('compose', 'reverse', 'stem', 'solve', 'repair', 'audit')


def rat(v):
    return sp.nsimplify(sp.sympify(v))


def q(v):
    """Exact value as a plain string. Integers stay integers, fractions stay p/q."""
    if isinstance(v, (tuple, list)):
        return '(' + ','.join(q(i) for i in v) + ')'
    v = rat(v)
    if v.is_Integer:
        return str(int(v))
    r = sp.Rational(v)
    return str(r.p) if r.q == 1 else f'{r.p}/{r.q}'


def fmt(expr):
    """Readable polynomial text: -2x²+4x+16."""
    s = sp.sstr(sp.expand(expr)).replace('**2', '²').replace('*', '').replace(' + -', ' - ')
    return s


def fmtpt(pt):
    return '(' + ','.join(str(rat(c)) for c in pt) + ')'


def det3(P, Q, R):
    return sp.Matrix([[rat(P[0]), rat(P[1]), 1],
                      [rat(Q[0]), rat(Q[1]), 1],
                      [rat(R[0]), rat(R[1]), 1]]).det()


def parabola(A, B, C):
    ax, ay = rat(A[0]), rat(A[1])
    bx, by = rat(B[0]), rat(B[1])
    cx, cy = rat(C[0]), rat(C[1])
    assert ay == 0 and by == 0, (A, B)
    a = cy / ((cx - ax) * (cx - bx))
    f = sp.expand(a * (X - ax) * (X - bx))
    for pt in (A, B, C):
        assert sp.simplify(f.subs(X, rat(pt[0])) - rat(pt[1])) == 0, pt
    return a, f


def area_expr(f, Q, S):
    """Signed doubled-area/2 for triangle with vertices (x,f), Q, S."""
    return sp.expand(det3((X, f), Q, S)) / 2


def max_area(f, Q, S, lo, hi, closed=(True, True)):
    """Maximum of |area| for x strictly or weakly inside (lo,hi)."""
    lo, hi = rat(lo), rat(hi)
    det = area_expr(f, Q, S)
    poly = sp.Poly(sp.expand(det), X)
    cands = [(lo, bool(closed[0])), (hi, bool(closed[1]))]
    if poly.degree() == 2:
        a2, a1, _ = poly.all_coeffs()
        v = -a1 / (2 * a2)
        if lo < v < hi:
            cands.append((v, True))
    for r in sp.solve(poly.as_expr(), X):
        if r.is_real and lo < r < hi:
            cands.append((sp.nsimplify(r), True))
    best = None
    for xv, inner in cands:
        s = sp.simplify(sp.Abs(det.subs(X, xv)))
        if not s.is_real:
            continue
        key = (rat(s), inner)
        if best is None or key > best[0]:
            best = (key, xv, inner)
    assert best is not None
    (s, _), xv, inner = best
    return dict(smax=q(s), x=q(xv), y=q(sp.simplify(f.subs(X, xv))), attained=inner)


def vertex(f):
    xv = sp.solve(sp.diff(f, X), X)[0]
    return [q(xv), q(sp.simplify(f.subs(X, xv)))]


# ---------------------------------------------------------------- T1 compute
def area_problem(p):
    A, B, C = p['A'], p['B'], p['C']
    a, f = parabola(A, B, C)
    m = max_area(f, B, C, 0, B[0], (False, False))
    return dict(kind='t1_area', a=q(a), eq='y=' + fmt(f).replace(' ', ''),
                vertex=vertex(f), smax=m['smax'], x=m['x'], point=[m['x'], m['y']],
                attained=m['attained'], interval=f'(0,{rat(B[0])})')


def reverse_area(p):
    A, B = p['A'], p['B']
    target = rat(p['target_smax'])
    base = abs(rat(B[0]) - rat(A[0]))
    height = 2 * target / base
    xv = (rat(A[0]) + rat(B[0])) / 2
    a = height / ((xv - rat(A[0])) * (xv - rat(B[0])))
    assert a < 0, a
    f = sp.expand(a * (X - rat(A[0])) * (X - rat(B[0])))
    smax = base * height / 2
    assert smax == target
    return dict(kind='t1_reverse', a=q(a), eq='y=' + fmt(f).replace(' ', ''),
                target_smax=q(target), smax=q(smax), point=[q(xv), q(height)])


def stem_interval(p):
    A, B, C = p['A'], p['B'], p['C']
    a, f = parabola(A, B, C)
    m = max_area(f, B, C, p['lo'], p['hi'], (True, True))
    return dict(kind='t1_stem', a=q(a), eq='y=' + fmt(f).replace(' ', ''),
                smax=m['smax'], x=m['x'], point=[m['x'], m['y']], attained=m['attained'],
                interval=f'[{rat(p["lo"])},{rat(p["hi"])}]')


def claim_area(p):
    A, B, C = p['A'], p['B'], p['C']
    a, f = parabola(A, B, C)
    m = max_area(f, B, C, 0, B[0], (False, False))
    cx, cs = rat(p['claim_x']), rat(p['claim_s'])
    s_at = sp.simplify(sp.Abs(area_expr(f, B, C).subs(X, cx)))
    assert s_at == cs, (s_at, cs)
    assert cs < rat(m['smax']), (cs, m)
    return dict(kind='t1_claim', eq='y=' + fmt(f).replace(' ', ''),
                smax=m['smax'], point=[m['x'], m['y']], vertex=vertex(f),
                claim_x=q(cx), claim_s=q(cs), value_at_claim=q(s_at),
                claim_point=[q(cx), q(sp.simplify(f.subs(X, cx)))],
                claim_false=True, interval=f'(0,{rat(B[0])})')


# ---------------------------------------------------------------- T2 compute
def fence(p):
    L, W, S = rat(p['L']), rat(p['W']), rat(p['S'])
    roots = sorted(sp.solve(sp.Eq(X * (L - 2 * X), S), X), key=lambda r: float(r))
    rows = []
    for xv in roots:
        par = L - 2 * xv
        rows.append(dict(x=q(xv), parallel=q(par), area=q(xv * par),
                         feasible=bool(par > 0 and par <= W)))
    assert all(r['area'] == q(S) for r in rows)
    assert all(bool(rat(r['parallel']) > 0) for r in rows)
    feas = [r for r in rows if r['feasible']]
    return dict(kind='t2_fence', fence=q(L), wall=q(W), area=q(S),
                roots=[r['x'] for r in rows], rows=rows, feasible=[r['x'] for r in feas],
                feasible_count=len(feas), unique=len(feas) == 1)


def price(p):
    p0, cost, n, inc, target = (rat(p[k]) for k in ('price', 'cost', 'demand', 'step', 'target'))
    ds = sorted(sp.solve(sp.Eq((p0 - X - cost) * (n + inc * X), target), X), key=lambda r: float(r))
    out = [dict(d=q(d), price=q(p0 - d), profit=q((p0 - d - cost) * (n + inc * d))) for d in ds]
    assert all(o['profit'] == q(target) for o in out)
    return dict(kind='t2_price', cost=q(cost), base_price=q(p0), base_demand=q(n),
                step=q(inc), target=q(target), solutions=out)


def claim_fence(p):
    base = fence(p)
    assert len(base['roots']) == 2 and base['feasible_count'] == 1, base
    base = dict(base, kind='t2_claim', claim_all_feasible=True, claim_false=True)
    return base


# ---------------------------------------------------------------- T3 compute
def similar_parallel(p):
    AD, DB, BC = rat(p['AD']), rat(p['DB']), rat(p['BC'])
    AB = AD + DB
    DE = AD * BC / AB
    return dict(kind='t3_parallel', AB=q(AB), ratio=q(AD / AB), DE=q(DE), BC=q(BC),
                check='DE/BC=' + q(DE / BC))


def similar_reverse(p):
    BC, DE = rat(p['BC']), rat(p['DE'])
    cad, cdb = rat(p['canonical_AD']), rat(p['canonical_DB'])
    assert DE < BC
    assert cad / (cad + cdb) * BC == DE, (cad, cdb, BC, DE)
    g = sp.gcd(sp.Integer(DE.p), sp.Integer((BC - DE).p))
    scale = sp.Rational(1, 1) if DE.q == 1 and (BC - DE).q == 1 else None
    assert scale is not None
    return dict(kind='t3_reverse', BC=q(BC), DE=q(DE), ratio=q(DE / BC),
                AD_DB_ratio=f'{int(DE / g)}:{int((BC - DE) / g)}',
                canonical_AD=q(cad), canonical_DB=q(cdb), check_DE=q(cad / (cad + cdb) * BC))


def right_similar(p):
    AC, BC = rat(p['AC']), rat(p['BC'])
    AB = sp.sqrt(AC ** 2 + BC ** 2)
    assert AB.is_rational, AB
    CD = AC * BC / AB
    AD = AC ** 2 / AB
    BD = BC ** 2 / AB
    assert sp.simplify(AD + BD - AB) == 0
    assert sp.simplify(CD ** 2 - AD * BD) == 0
    return dict(kind='t3_rtsim', AB=q(AB), CD=q(CD), AD=q(AD), BD=q(BD))


def ratio_ae(p):
    AB, AD, AC = rat(p['AB']), rat(p['AD']), rat(p['AC'])
    AE = AD * AC / AB
    wrong = AD * AB / AC
    assert wrong != AE
    return dict(kind='t3_ratio', ratio=q(AD / AB), AE=q(AE), check='AD/AB=' + q(AD / AB),
                claim_AE=q(wrong), claim_false=wrong != AE)


# ---------------------------------------------------------------- T4 compute
def ball(p):
    r, b = rat(p['red']), rat(p['blue'])
    return dict(kind='t4_ball', red=q(r), blue=q(b), total=q(r + b), p_red=q(r / (r + b)))


def ball_reverse(p):
    prob = sp.Rational(rat(p['p_num']), rat(p['p_den']))
    total = rat(p['total'])
    r = prob * total
    assert r.is_Integer and 0 < r < total
    return dict(kind='t4_ball_reverse', p_red=q(prob), total=q(total),
                red=q(r), blue=q(total - r), check=q(r / total))


def stats(p):
    data = [rat(v) for v in p['data']]
    n, mean = rat(p['n']), rat(p['mean'])
    assert n == len(data) + 1
    xv = n * mean - sum(data)
    full = data + [xv]
    assert sum(full) / n == mean
    var = sum((v - mean) ** 2 for v in full) / n
    return dict(kind='t4_stats', x=q(xv), mean=q(mean), variance=q(var),
                data=[q(v) for v in full])


def same_color(p):
    r, b = rat(p['red']), rat(p['blue'])
    n = r + b
    with_rep = (r / n) ** 2 + (b / n) ** 2
    without = (r * (r - 1) + b * (b - 1)) / (n * (n - 1))
    mode = p['mode']
    assert mode in ('with', 'without')
    answer = with_rep if mode == 'with' else without
    return dict(kind='t4_same', red=q(r), blue=q(b), mode=mode,
                with_replacement=q(with_rep), without_replacement=q(without), answer=q(answer))


def claim_same(p):
    base = same_color(p)
    mode = base['mode']
    wrong = base['without_replacement'] if mode == 'with' else base['with_replacement']
    assert wrong != base['answer']
    return dict(base, kind='t4_claim', claim_value=wrong, claim_false=True)


# ------------------------------------------------------------- template table
COMPUTE = {
    't1_compose_area': area_problem,
    't1_solve_area': area_problem,
    't1_reverse_area': reverse_area,
    't1_stem_interval': stem_interval,
    't1_claim_repair': claim_area,
    't1_claim_audit': claim_area,
    't2_compose_fence': fence,
    't2_solve_fence': fence,
    't2_reverse_fence': fence,
    't2_stem_price': price,
    't2_claim_repair': claim_fence,
    't2_claim_audit': claim_fence,
    't3_compose_ratio': similar_parallel,
    't3_reverse_ratio': similar_reverse,
    't3_stem_rtsim': right_similar,
    't3_solve_ratio': ratio_ae,
    't3_claim_repair': ratio_ae,
    't3_claim_audit': ratio_ae,
    't4_compose_ball': ball,
    't4_reverse_ball': ball_reverse,
    't4_stem_stats': stats,
    't4_solve_same': same_color,
    't4_claim_repair': claim_same,
    't4_claim_audit': claim_same,
}


def reference(rec):
    return COMPUTE[rec['template']](rec['params'])


# --------------------------------------------------------------- self testing
def self_test():
    """Prove the reference engine rejects tampered values and that claims fail."""
    x = X
    # Anchor from the handoff: A(-1,0) B(3,0) C(0,3) -> 27/8 at P(3/2,15/4).
    a, f = parabola([-1, 0], [3, 0], [0, 3])
    assert sp.expand(f - (-x ** 2 + 2 * x + 3)) == 0
    m = max_area(f, [3, 0], [0, 3], 0, 3, (False, False))
    assert m['smax'] == '27/8' and (m['x'], m['y']) == ('3/2', '15/4'), m
    # Handoff development example: A(-2,0) B(4,0) C(0,8) -> 8 at P(2,8).
    a, f = parabola([-2, 0], [4, 0], [0, 8])
    m = max_area(f, [4, 0], [0, 8], 0, 4, (False, False))
    assert m['smax'] == '8' and (m['x'], m['y']) == ('2', '8'), m
    # Open interval endpoint is a supremum, not an attained maximum.
    n = max_area(f, [4, 0], [0, 8], 0, 2, (False, False))
    assert n['attained'] is False and n['smax'] == '8', n
    # Closed sub-interval: the endpoint maximum is attained and equals 6.
    n = max_area(f, [4, 0], [0, 8], 0, 1, (False, True))
    assert n['attained'] is True and n['smax'] == '6', n
    # Reject a tampered reference: the claim value must not equal the maximum.
    try:
        claim_area(dict(A=[-4, 0], B=[4, 0], C=[0, 16], claim_x=2, claim_s=6))
    except AssertionError:
        pass
    else:
        raise AssertionError('claim at the true maximum must be rejected')
    # Reject a wrong fence window: no feasible root must fail the pair assertion.
    try:
        claim_fence(dict(L=40, W=30, S=192))
    except AssertionError:
        pass
    else:
        raise AssertionError('two feasible roots must not pass the claim pair')
    # Similarity: inverted correspondence must differ from the true AE.
    r = ratio_ae(dict(AB=10, AD=4, AC=15))
    assert r['AE'] == '6' and r['claim_AE'] == '8/3'
    # Probability: with/without replacement must differ.
    s = same_color(dict(red=2, blue=3, mode='without'))
    assert s['without_replacement'] == '2/5' and s['with_replacement'] == '13/25'
    # Statistics: mean and population variance.
    st = stats(dict(data=[4, 6, 8, 10], n=5, mean=8))
    assert st['x'] == '12' and st['variance'] == '8'
    print('PASS: independent references, anchor 27/8, and tampered claims rejected')


if __name__ == '__main__':
    self_test()
