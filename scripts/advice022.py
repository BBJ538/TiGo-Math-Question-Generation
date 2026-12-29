"""Generic post-training design critique only."""
import review_v016 as api
import sys
api.OUT=api.ROOT/'experiments/co22/advice'
queries=[
'初中数学命题要求同一约束连续设计两题。常见失败是第二题数学正确但仍沿用第一题的关键运算。如何做一个小型无训练对照来分离原始选择、提示、程序排除重复三者的贡献？禁止按标准答案替模型选题。限220字。',
'请给出检验中考数学命题模型是否只会照抄上一个JSON方案的实验建议。怎样区分被强迫换选项和真正理解了原要求？限200字。',
'在有限题型的中学数学双设计测评中，两个答案都正确但关键方法相同。提出可执行的更严格判据，特别是三角形面积和函数不等式，不要给具体样题。限200字。']
if __name__=='__main__':
    try:
        for i,q in enumerate(queries):print(api.request('post'+str(i),q,620))
    except api.ConfigError as e:sys.exit(str(e))
