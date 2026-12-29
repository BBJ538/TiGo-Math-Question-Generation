"""General teacher prompts only, independent from local questions and evaluation records."""
import review_v016 as api
import sys
api.OUT=api.ROOT/'experiments/co21/advice'
jobs=[
'在初中矩形应用题中，已知面积、限定长大于宽且两者为正整数，如何让学生区分“周长、靠墙三边总长、长宽差、长比两倍宽多定值”这四类方程？请给三条互相对照的命题训练建议并指出可能有两个可行解的情形。限250字。',
'结构化数学命题模型可能会为了与前案不同而忽略第二题原有约束。请给出一个不靠额外重试的训练对照实验，旨在同时维持正确性并更换关键步骤。如何防止学到机械翻转？限250字。',
'评审中考数学的双题命题能力时，如何区分解法变化和换参数？针对直线与抛物线交点不等式、斜弦与水平弦面积、同色与异色抽球，指出各一个易被高估的例子和改进判据。限250字。']
if __name__=='__main__':
    try:
        for i,q in enumerate(jobs):print(api.request('diagnose'+str(i),q,800))
    except api.ConfigError as e:sys.exit(str(e))
