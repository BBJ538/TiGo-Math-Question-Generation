"""Post-measurement discussion of generic task design, without project data."""
import review_v016 as api
import sys
api.OUT=api.ROOT/'experiments/co20/advice'
Q={
'rectangle':'为初中数学结构化命题做一次教学设计。学生总把“长比宽两倍多给定量”与“长大于宽两倍”“给定周长”混用。请给三组不含数值的最小差异对，其中一组控制情境变化。指出每个语句的等式或不等式，如何用程序检验关系而不代替模型选择关系？限350字。',
'sim':'在三角形ABC里内截线DE平行BC。需要训练命题模型区分求边、求面积、求面积比，防止直接给待求量。给四个通用反例及检查依据，分别覆盖已知量泄露、不充分、冗余、目标量混淆。不要用具体数字。限350字。',
'open':'初中数学命题模型要连续做两个有效设计，如何判定第二个改变了解题思路而非换数字？描述一个可执行的对照实验，隔离模型变化与程序自动替换字段，处理提示措辞漂移、模型总给相同组合。限300字。'}
if __name__=='__main__':
    try:
        for k,p in Q.items():api.request(k,p,850)
    except api.ConfigError as e:sys.exit(str(e))
