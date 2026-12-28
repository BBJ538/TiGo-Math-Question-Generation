"""Public, fixed generation instructions only. No local examples or student answers in prompts."""
from pathlib import Path
import sys,json
import review_v016 as client
OUT=Path(__file__).resolve().parents[1]/'experiments/hunan_v017/gateway'
PROMPTS={
'count':'两种物品按单价反求数量。每行 [a,b,x,y,n,t,w]，a>b 为两种单价，差至少3，x,y为各自数量且不相等，均取2至30的整数。n=x+y，t=ax+by，w=t+1是使数量无整数解的错误金额。另给四组不同文体用品名称，每组两个，各用中文，不带单位。',
'price':'从两笔购买反求两种物品的正整数单价。每行 [a,b,c,d,x,y,s,t,w]，第一笔各买a,b件，第二笔各买c,d件，单价x,y不等。a,b,c,d为1到6的整数且 ad−bc>b，x,y为2到15的整数，s=ax+by，t=cx+dy，w=t+1是使单价无整数解的错误金额。另给四组不同日用品名称，每组两个，各用中文，不带单位。',
'balls':'不放回任取两球求异色概率。每行 [a,b,p,q,r,s]，两色数量a,b介于3到16且不相等，p/q为正确最简分数 2ab/((a+b)(a+b-1))，r/s为错误地当作放回所得最简分数 2ab/(a+b)^2。另给四组不同的颜色名称，每组两个，各用单个汉字表示。',
'axis':'二次函数 y=k−(x−h)²，闭区间[L,R]严格在轴左侧。每行 [h,k,L,R,m,M,w]，h在2到12，k在5到40，0≤L<R<h，区间长度至少2，m为最小值，M为最大值，w=h+1是让区间跨轴的错误右端点。另给空数组。',
'mean':'五个正整数 a,b,b,c,d 递增排列（只有b重复），平均数为b。每行 [a,b,c,d,w]，1≤a<b<c<d≤35，a+c+d=3b，w=d+1是破坏均值的错误末项。另给空数组。',
'sim':'三角形内平行线相似，AD=a，DB=b，BC=c，DE=x。每行 [a,b,c,x,w]，a,b各为2到12且不等，c在8到40，x=ac/(a+b)和w=bc/(a+b)必须是不同的正整数，w为误把DB当AD的错误答案。另给空数组。'}
def prompt(g):
    return ('你是初中数学命题教师。请先选答案再反推条件，原创12组不同数据和对应单一错误的反例，逐组复算。'+PROMPTS[g]+
            '只回复一个严格JSON对象，rows为12个整数数组，names为末尾要求的四组名称（或空数组），不要解释、代码或额外字段。')
def main():
    client.OUT=OUT
    for g in PROMPTS:
        raw=client.request(g,prompt(g),1600)
        print(g,'chars',len(raw))
if __name__=='__main__':
    try:main()
    except client.ConfigError as exc:sys.exit(str(exc))
