"""Five post-training examples, model chooses both type and values. Keep request violations."""
from design_v011 import one
from generate_v010 import DEST,MODEL,NEW,ROOT,local
from evaluate_v010 import read,write
from math_v010 import chord
from check_v012 import verify_added
from verify_math_v005 import max_area,parabola
from collections import Counter

BRIEFS=[
 ('请用二次函数和斜弦设计一道面积最值题，点P在第一象限内，要求最大值能取到。',4,'弦面积'),
 ('设计一道动点区间限制的二次函数面积题，要求动点在开区间内，面积有上界却取不到最大值。',5,'弧段'),
 ('用三面围栏靠墙的情境设计一道应用题，要求列方程后需要舍去一个根。',3,'围栏'),
 ('在三角形中设计一道通过平行线证明相似、再求线段长度的题目。',3,'相似'),
 ('请出一道袋中有两种颜色球、连续不放回随机取两个球、求同色概率的题。',3,'摸球')
]

def verify(row):
    p=row['params']
    if row['kind']=='弧段':
        B,C=[p['b'],0],[0,p['c']]
        _,f=parabola([-p['u'],0],B,C)
        side=p['side']
        lo,hi=(-3,-1) if side=='左侧闭区间' else (1,p['b']//2)
        m=max_area(f,B,C,lo,hi,(side!='开区间端点',)*2)
        v=row['verify']
        assert (m['smax'],m['x'],m['y'],m['attained'])==(v['smax'],v['px'],v['py'],v['attained'])
    else:verify_added([row])

if __name__=='__main__':
    dst=NEW/'design.jsonl'
    if not dst.exists():
        seen={r['stem'] for p in [DEST/'designs.jsonl',ROOT/'data/v012/bank.jsonl'] for r in read(p)}
        rows=[]
        with local(MODEL) as (cl,url):
            for prompt,level,k in BRIEFS:
                try:
                    row=one(cl,url,prompt,level,None,seen)
                    verify(row)
                    row['meets_request']=row['kind']==k and (
                         k!='弧段' or not row['verify']['attained']) and (
                         k!='摸球' or row['params'].get('mode')=='不放回')
                except ValueError as err:
                    row=dict(request=prompt,kind='未生成',meets_request=False,reason=str(err))
                rows.append(row)
                print(row['kind'],row['meets_request'],row.get('params'))
        write(dst,rows)
    rows=read(dst)
    assert len(rows)==5
    n=sum(r['meets_request'] for r in rows)
    out=['# v0.12 参与设计的五道题',f'5 条命题请求中有 {n} 条满足指定构型与附加条件。8B 从五类预设题型和候选参数中选择，程序构造题干、编写解析并验算。难度是输入目标，未实测。原始不合格项一并保留。']
    for i,(r,(request,level,k)) in enumerate(zip(rows,BRIEFS),1):
        assert r['request']==request
        if 'stem' in r:verify(r)
        status='满足要求' if r['meets_request'] else '未满足要求'
        out+=[f'## {i}　{status}',request]
        if 'stem' in r:out+=['~~~text\n'+r['stem']+'\n【答案】'+r['answer']+'\n【解析】'+r['solution']+'\n~~~']
        else:out+=[r['reason']]
        if not r['meets_request']:out+=['请核对构型、动点区间或抽取条件。']
    (ROOT/'reports/v0.12协同命题.md').write_text('\n\n'.join(out)+'\n','utf8')
    print('Joint tests',n,'of',len(rows))
