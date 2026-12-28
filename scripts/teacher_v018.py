"""Collect fixed generic tasks and short teaching hints. No training rows sent."""
from pathlib import Path
import sys
import review_v016 as api
OUT=Path(__file__).resolve().parents[1]/'experiments/hunan_v018/gateway'
SPECS={
'count':('两种商品单价分别为{a}、{b}元，预设各买{x}、{y}件。反求总件数和总金额，编题让学生求各自件数。','单价分别为{a}、{b}元，共买{n}件，记账{w}元。件数均须为正整数。仅将金额{edit}，求两种件数。'),
'price':('两商品单价分别预设为{x}元、{y}元。先各买{a}件和{b}件，再各买{c}件和{d}件，反推两笔金额，出题求单价。','两商品单价固定且为正整数元。第一次分别买{a}、{b}件共{s}元，第二次分别买{c}、{d}件共{w}元。只将第二笔金额{edit}，求单价。'),
'balls':('仅有{a}个{u}球和{b}个{v}球，除颜色外相同。编一道随机不放回抽两球求异色概率的填空题，留空。','仅有{a}个{u}球和{b}个{v}球，除颜色外相同。随机不放回取两球。有人按放回抽取算得异色概率为{bad}，修正算法并求正确概率。'),
'axis':('开口向下，顶点({h},{k})，二次项系数为负一。区间左端{L}、长{d}且须严格在轴左侧。给出函数和区间，出题求轴及区间最小值和对应自变量。','已知{f}，区间[{L},{w}]应严格位于对称轴左侧且长{d}。保留左端点，修正右端点并求最小值和取得位置。'),
'mean':('五数{a}、{b}、{b}、{c}、{d}。用最后一项为未知数，反求均值，编题求该未知数与中位数。','有五数{a}、{b}、{b}、{c}、{w}。仅改末项为大于{c}的整数，使平均数、中位数和唯一众数相同。求新末项。'),
'sim':('△ABC中D、E分别在边AB、AC上，DE∥BC。AD={a}、DB={b}，预设DE={x}。反算BC并编题，先证明相似再求DE。','△ABC中D、E分别在边AB、AC上，DE∥BC。AD={a}、DB={b}、BC={c}。有人用DB/AB算得DE={w}，纠正并求DE。')}
def prompt(g):
    a,b=SPECS[g]
    return ('请为初中数学命题教师写中文训练指令。原型一：'+a+' 要求先计算后写题干，末尾独立求解验算，题干不泄露待求答案。原型二：'+b+
     ' 要求独立判错，说明依据，修正并验算。每个原型各改写两种自然简洁的指令，每条保留该原型全部花括号占位符、顺序含义和条件。{edit}将直接替换为调整动作和金额，不要另加方向。另给两条简短准确的教学原则，一条用于反推，一条用于验算，各不超过四十字，无数字、无变量、无占位符。仅输出JSON对象，reverse、repair、notes三个键，值各为两个字符串组成的数组。')
if __name__=='__main__':
    api.OUT=OUT
    try:
        for g in SPECS:
            result=api.request(g,prompt(g),1200)
            print(g,len(result))
    except api.ConfigError as e:sys.exit(str(e))
