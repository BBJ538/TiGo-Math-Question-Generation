import review_v016 as api
from teacher022 import jobs
import sys
api.OUT=api.ROOT/'experiments/co22/gateway'
def refine():
    for tag,text,_ in list(jobs())[:6]:
        if tag in ('base0','base3'):continue
        x=text.split('“')[1].split('”')[0]
        yield 'full'+tag[-1],f'同义改写练习。给下面一段话写两个不同的完整版本，每个版本都必须单独包含原文所有条件和要求。不能拆成两句分摊条件。只输出JSON数组 ["第一份完整版本","第二份完整版本"]。原文：{x}。',520
    yield 'wall','长方形长L宽W都是正整数，L>W，一条长边贴墙，另三边和为L+2W。找三组满足 W1<W2<2W1 的不同正整数宽度。每组令 L1=2W2，L2=2W1，给出两种对应尺寸共享的面积和围栏总长。只返回三行整数的JSON数组，每行是[W1,W2,面积,围栏总长]。',500
if __name__=='__main__':
    try:
        for j in refine():api.request(*j)
    except api.ConfigError as e:sys.exit(str(e))
