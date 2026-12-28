"""One-off offline design. Independent from the frozen evaluations. No parameter supplied by the scorer."""
import argparse,json
from generate_v010 import DEST,MODEL,local,sample
from math_v010 import make,chord
from evaluate_v010 import read

OPTIONS={
    '弦面积':dict(u=[2,3,4,5,6],b=[3,4,5,6,8,9,10,12],c=[6,8,9,12,15,18,24,30,36]),
    '围栏':dict(r=[2,3,4,5,6,7],s=[8,9,10,11,12,13,14,15],place=['花圃','苗圃','菜园','训练场']),
    '相似':dict(AD=[2,3,4,5,6,7,8,9,10],DB=[3,4,5,6,7,8,9],BC=[8,9,10,12,14,15,16,18,20]),
    '摸球':dict(red=[2,3,4,5,6,7,8,9],blue=[5,6,7,8,9,10,11,12],mode=['放回','不放回']),
    '弧段':dict(u=[2,3,4,5],b=[4,6,8,10],c=[8,12,16,20,24],side=['左侧闭区间','开区间端点','闭区间端点'])
}
CONTRACT={
    '弦面积':'二次函数与斜弦面积。A(-u,0)、B(b,0)、C(0,c)，第一象限的P与B、C构成三角形。求抛物线及面积最大值。',
    '弧段':'二次函数与区间最值。A(-u,0)、B(b,0)、C(0,c)，改变动点区间，考查最大面积能否取到。',
    '围栏':'靠墙三边栅栏，一元二次方程两根r<s，只有大根满足墙长限制，指定场地。',
    '相似':'用平行线截三角形，已知 AD、DB、BC，证明相似并求 DE。',
    '摸球':'摸两次求同色概率，决定有无放回及红蓝球个数。'
}

def one(client,url,request,level,only,seen):
    # Use only the allowed vocabulary. Numeric verification stays separate.
    choices=[only] if only else list(OPTIONS)
    context=f'命题要求为“{request}”，难度{level}/5。可用构型为'+json.dumps({k:CONTRACT[k] for k in choices},ensure_ascii=False)
    kind=sample(client,url,context+'。选择一个最合适的构型，返回kind。',{'kind':choices},2023)['kind']
    fields={k:v.copy() for k,v in OPTIONS[kind].items()}
    for i in range(3):
        p=sample(client,url,context+'。已选'+kind+'。决定题设参数，允许值为'+json.dumps(fields,ensure_ascii=False),fields,2023)
        if kind=='弧段':
            b=p['b']
            lo,hi,closed={'左侧闭区间':(-3,-1,True),'开区间端点':(1,b//2,False),'闭区间端点':(1,b//2,True)}[p['side']]
            d=chord(p['u'],b,p['c'],lo,hi,closed)
        else:d=make(kind,p)
        if d['stem'] not in seen:
            seen.add(d['stem'])
            return dict(request=request,target_level=level,kind=kind,params=p,attempts=i+1,
                        **{k:d[k] for k in ['stem','answer','solution','verify']})
        key=list(fields)[i%len(fields)]
        if len(fields[key])>1:fields[key].remove(p[key])
    raise ValueError('重复题目，三次均未通过。')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='在五类题型中选构型和参数。难度为目标值，未做实测校准。')
    parser.add_argument('request')
    parser.add_argument('--kind',choices=list(OPTIONS))
    parser.add_argument('--level',type=int,choices=[3,4,5],default=4)
    parser.add_argument('--model',choices=['v009','v012'],default='v009')
    args=parser.parse_args()
    seen={x['stem'] for x in read(DEST/'designs.jsonl')}
    seen.update(x['stem'] for x in read(DEST.parents[1]/'data/v012/bank.jsonl'))
    with local(MODEL if args.model=='v012' else None) as (client,url):
        result=one(client,url,args.request,args.level,args.kind,seen)
        print(json.dumps(result,ensure_ascii=False,indent=2))
