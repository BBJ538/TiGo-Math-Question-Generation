"""Second opinion on diagnostic design, using generic instructions only."""
from teacher_d19 import api,OUT,sys
Q={
'methods':'初中数学出题模型评估中，为什么同一组算式只报终值和先列过程可能表现不同？如何区分算术、题干约束丢失、无效验算这三类问题？请给出一个低成本、等步数的下一轮对照实验和一个反例。不要假设具体实验结果。限350字。',
'checks':'为初中数学命题模型设计自检训练准则。题型包含统计量、两种商品单价、整数约束、区间最值。怎样让模型既发现自己的错误又不误改正确题目？列出能用本地程序确切判分的指标、样本平衡和防止测试泄漏的办法。限350字。'}
if __name__=='__main__':
    api.OUT=OUT.parent/'advice'
    try:
        for k,p in Q.items():api.request(k,p,830)
    except api.ConfigError as exc:sys.exit(str(exc))
