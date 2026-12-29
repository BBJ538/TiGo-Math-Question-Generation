"""Public concepts only, never send local test answers or weights."""
import review_v016 as api
import sys
api.OUT=api.ROOT/'experiments/co23/gateway'
topics=['三角形在水平弦和斜弦上的面积最值，取抛物线弧内的动点','三角形内截线平行底边后的相似比乘除与面积比','矩形长宽的和式与差式、长边靠墙的三边和','两色球有放回及不放回和统计量缺项','直线与抛物线的函数值比较、解集选根内或根外']
def jobs():
    for i,s in enumerate(topics):
        yield 'audit'+str(i),'初中数学命题多样性测试。题类为'+s+'。给出一个只换数字仍同法的陷阱、一个可让两题解题步骤不同的要求和一个无法更换关键动作的限制。每条不超过60字。不写参考答案。',540
    for i,s in enumerate(['两个方案都须满足同一命题要求。第二道要换关键运算，禁止只改数字或场景。若条件下无法换法，明确拒绝。','设计一道原创的九年级数学练习，题干与设问必须完整，答案和推导由程序另行完成。']):
        yield 'word'+str(i),'将下文改写为三个独立完整的同义指令，每条都需保留所有要求。只输出由三条字符串组成的JSON数组。原文为“'+s+'”',630
    for i,s in enumerate(['四组共用同一第一题，比较提示已用动作、解码时排除该动作及两者组合。怎样避免根据标准答案过滤造成虚高？','如何混排能换解法和不能换解法的任务，避免测出靠题型或提示格式猜拒绝的捷径？','如何把同义的两条要求作为配对单元比较四种策略，区分数学正确、动作不同、真实解法不同？']):
        yield 'design'+str(i),s+'限200字，只给具体建议。',550
if __name__=='__main__':
    try:
        for job in jobs():api.request(*job)
    except api.ConfigError as e:
        z=e.__context__
        while z:
            print(type(z).__name__,getattr(z,'errno',None),getattr(z,'verify_message',None))
            z=z.__context__
        sys.exit(str(e))
