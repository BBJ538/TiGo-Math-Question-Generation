"""Five additional one-shot probes. No references provided to the model."""
from round2 import p, PeftModel
PROMPTS=[
"中考数学｜填空题｜难度 1/5｜考点：中位数。使用五个互不相同的整数，给出一个生活情境。",
"中考数学｜单选题｜难度 1/5｜考点：等可能事件的概率。以抽取彩色小球为背景，考查一次抽取的概率。",
"中考数学｜填空题｜难度 2/5｜考点：三角形中位线。给出一条中位线的长度，求第三边的长度。",
"中考数学｜解答题｜难度 2/5｜考点：一元一次不等式组。要求解集有上界和下界，写出解题步骤。",
"中考数学｜解答题｜难度 3/5｜考点：方程组与利润。围绕文具店销售两种商品设计两问，先求单价，再求利润。"
]
if __name__=="__main__":
    base,tok=p.load()
    model=PeftModel.from_pretrained(base,p.OUT,is_trainable=False)
    samples=[]
    for prompt in PROMPTS:
        samples.append(p.generate(model,tok,prompt,320))
        p.save(p.RUN/"extra.json",samples)
        print(samples[-1],flush=True)
