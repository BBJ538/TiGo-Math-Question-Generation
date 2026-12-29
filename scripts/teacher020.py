"""Public-only collocations and adversarial cases. No local records in prompts."""
import review_v016 as api
import sys
api.OUT=api.ROOT/'experiments/co20/gateway'
TEXT=[
'已知抛物线上两定点A、B，求弧AB内动点P使三角形PAB面积最大时的面积和P坐标',
'在三角形ABC中，D、E分别是边AB、AC的内点，DE平行BC，第一问证明三角形ADE与ABC相似，第二问按另给的要求设计',
'矩形实际问题，给面积和一个长宽关系，列一元二次方程求唯一一组正整数长宽，长大于宽',
'从红蓝两种球中随机抽取两次求指定颜色事件的概率，放回规则和事件另定',
'给五个正整数的平均数与其中四个数，求缺失值以及指定的另一个统计量',
'给一次函数和二次函数，求两个不同交点的坐标及一次函数值大于二次函数值的自变量范围']
def jobs():
    for i,t in enumerate(TEXT):
        yield f'base{i}',f'将下面的初中数学命题要求写成六个自然、简短、意思相同的中文版本。保持数学符号与全部条件，不加具体数字、附加关系或答案。每句可衔接额外条件。仅返回6个字符串的JSON数组。原要求为“{t}”。',1100
    for i,targets in enumerate(['抛物线开口、水平弦与斜弦、函数大小比较','相似三角形边长、面积、面积比、条件是否充分','矩形周长、靠墙三边、长宽差和倍数','放回与否、两色球的同色异色、均值缺项和唯一众数']):
        yield f'errors{i}',f'为中考数学结构化命题训练列举四对易混淆的中文要求及各自应检查的数学约束。主题为{targets}。不写完整题和解答，不提供数据，强调哪些设问容易泄露待求量或组合不成立。限350字。',850
    yield 'checks','为受限的中考数学命题模型提出对照试验建议。已有步骤是按题型只让模型输出适用字段，再从同一起点做一次低学习率微调。如何区分字段删减收益、语言理解收益、重复模板与验算误判？限350字。',800
if __name__=='__main__':
    try:
        for tag,q,budget in jobs():api.request(tag,q,budget)
    except api.ConfigError as e:sys.exit(str(e))
