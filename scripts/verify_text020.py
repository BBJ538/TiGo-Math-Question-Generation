"""Recompute from rendered question text. Only read our closed text grammar; no eval."""
from eval020 import ROOT,D,RUN,load,put,dump,sha
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from math import isqrt
import re
def num(s):
    if s in ('','+'):return 1
    if s=='-':return -1
    return F(s.removeprefix('+'))
def polynomial(s):
    s=s.replace('−','-')
    if '(' in s:
        sign,off,c=re.fullmatch(r'(-?)\(x([+-][0-9/]+)?\)²([+-][0-9/]+)?',s).groups()
        m=num(sign);h=num(off) if off else 0
        return m,2*m*h,m*h*h+(num(c) if c else 0)
    a=b=c=0
    pieces=re.findall(r'[+-]?[^-+]+',s)
    assert ''.join(pieces)==s
    for piece in pieces:
        if piece.endswith('x²'):a=num(piece[:-2])
        elif piece.endswith('x'):b=num(piece[:-1])
        else:c=num(piece)
    return a,b,c
def values(s):return list(map(int,re.findall(r'-?\d+',s)))
def check(stem,answer):
    if stem.startswith('在抛物线'):
        a,b,c=polynomial(stem.split('y=')[1].split('上取')[0])
        def y(x):return a*x*x+b*x+c
        points=values(stem.split('上取')[1].split('。')[0])
        if len(points)==4:
            l,p,r,q=points
            assert y(l)==p and y(r)==q
        else:l,r=points
        assert l<r and a!=0
        # Vertical separation relative to the secant, with the interior extremum as sole maximizer.
        m=F(y(r)-y(l),r-l)
        h=F(m-b,2*a)
        assert l<h<r
        area=abs(F(r-l,2)*(y(h)-y(l)-m*(h-l)))
        assert answer==f'最大面积为{area}，P({h},{y(h)})。',answer
    elif stem.startswith('在△'):
        giv=stem.split('DE∥BC，')[1].split('。')[0]
        v={k:int(x) for k,x in re.findall(r'(AD|DB|AB|AE|EC|DE|BC|面积为)=?(\d+)',giv)}
        if 'AD' in v:t=F(v['AD'],v.get('AB',v['AD']+v.get('DB',0)))
        elif 'AE' in v:t=F(v['AE'],v['AE']+v['EC'])
        else:t=F(v['DE'],v['BC'])
        assert 0<t<1
        ask=stem.split('（2）求')[-1].rstrip('。')
        sol={'DE的长':lambda:t*v['BC'],'BC的长':lambda:v['DE']/t,'AD的长':lambda:t*v['AB'],
             '△ADE与△ABC的面积比':lambda:t*t,'△ADE的面积':lambda:t*t*v['面积为']}[ask]()
        assert answer==f'△ADE∽△ABC，{ask}为{sol}。'
    elif stem.startswith('一块矩形'):
        area=int(re.search(r'面积为(\d+)',stem)[1]);bound=2 if '长大于宽的2倍' in stem else 1
        given=stem.split('平方米，')[1].split('。')[0]
        data=values(given)
        def valid(l,w):
            if '周长' in given:return 2*(l+w)==data[0]
            if '靠墙' in given:return l+2*w==data[0]
            return l-w*(data[0] if len(data)>1 else 1)==data[-1]
        sols=[(area//w,w) for w in range(1,isqrt(area)+1) if area%w==0 and area//w>bound*w and valid(area//w,w)]
        assert sols==[tuple(values(answer))],(stem,answer,sols)
    elif stem.startswith('袋'):
        r,u=values(stem)
        if '比蓝球多' in stem:
            assert (r+u)%2==0
            r,u=(r+u)//2,(r-u)//2
        n=r+u;replacement='不放回' not in stem
        pair=F(2*r*u,n*(n-1+replacement))
        assert min(r,u)>0 and F(answer)==(pair if '颜色不同' in stem else 1-pair)
    elif stem.startswith('五个'):
        mean,*data=values(stem)
        miss=5*mean-sum(data);data.append(miss)
        assert len(data)==5 and min(data)>0
        freq=Counter(data).most_common()
        if '众数' in stem:assert freq[0][1]>freq[1][1]
        assert values(answer)==[miss,freq[0][0] if '众数' in stem else sorted(data)[2]]
    else:
        assert stem.startswith('已知一次函数')
        z,m,d=polynomial(stem.split('f(x)=')[1].split('，')[0])
        a,b,c=polynomial(stem.split('g(x)=')[1].split('。')[0])
        assert z==0 and m!=0 and a!=0
        disc=(b-m)**2-4*a*(c-d);root=isqrt(int(disc))
        assert disc>0 and root*root==disc
        l,r=sorted([F(m-b+h,2*a) for h in [-root,root]])
        ran=f'{l}<x<{r}' if a>0 else f'x<{l}或x>{r}'
        assert answer==f'交点为({l},{m*l+d})、({r},{m*r+d})，{ran}。',(stem,answer)
def run(names):
    stats=Counter()
    for n in names:
        files=list((RUN/n).glob('*.json'));assert len(files)==140
        for f in files:
            r=load(f)['result']
            if r['pass_math']:
                check(r['item']['stem'],r['item']['answer']);stats[n]+=1
    for row in load(D/'feasible.json'):
        check(row['B']['stem'],row['B']['answer']);stats['program']+=1
    print(stats)
    if len(names)==6:put(D/'text_checks.json',dump(dict(counts=stats,script=sha(Path(__file__).resolve()))))
if __name__=='__main__':
    import sys
    run(sys.argv[1:])
