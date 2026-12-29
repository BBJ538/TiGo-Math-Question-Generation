"""Generic teacher requests only. No local examples or model output."""
import review_v016 as api
from teacher020 import TEXT
import sys
api.OUT=api.ROOT/'experiments/co21/gateway'
def jobs():
    for i,t in enumerate(TEXT):
        yield 'stem'+str(i),'请用初中教师语气写四种简短的同义命题指令，原意为“'+t+'”。保留数学条件，不要给例子、具体数值、答案。每种不超过65字。仅返回四个字符串的JSON数组。',800
    for i,t in enumerate(['水平弦与斜弦的面积最大值','相似三角形中的长度、面积比与实际面积','矩形给周长、靠墙三边和或长宽倍数差','两色球的抽取事件和统计数据缺项','直线与抛物线的交点与函数大小比较']):
        yield 'audit'+str(i),'针对中考数学命题中“'+t+'”，给出两种需要不同关键运算的设计、两种仅表面变化的反例，并各指出可能导致误判的陷阱。限220字。',650
    yield 'second','为数学教师写八条要求重新命制一道题的简洁指令。必须保留原始限制，改变关键解题步骤，不能只换数字、情境或写法。不要其他要求。只返回八个字符串组成的JSON数组。',950
    yield 'control','请审查一种数学命题微调对照设计。两组共享训练标签，一组输入附加一个与标签解题步骤不同的旧方案并要求另想一题。如何用低成本补测区分记模板、遵循排除指令和真正的数学能力？限250字。',700
if __name__=='__main__':
    try:
        for job in jobs():api.request(*job)
    except api.ConfigError as e:sys.exit(str(e))
