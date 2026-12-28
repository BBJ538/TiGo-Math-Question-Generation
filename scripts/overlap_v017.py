"""Textual overlap check. Not a measure of originality."""
import re
from check_v017 import TRAIN,read,paired,ROOT
from overlap_v013 import normalize,tokens
from preview_v017 import tag,write

def stem(text):
    body=re.sub(r'^\s*【(?:题目|试题|题干)】','',text)
    return normalize(re.split(r'【(?:解析|解答|答案|分析|验算|依据|证明|解法)】|\n(?:解析|答案|解)[：:]',body)[0])
def screen():
    bank={r['id']:stem(r['messages'][2]['content']) for r in read(TRAIN) if r['task']=='compose'}
    assert len(bank)==144 and all(bank.values())
    train={i:tokens(t) for i,t in bank.items()}
    lines=['# v0.17 命题文字重合检查',
        '取主测中的 12 项自主命题，以及新增的 6 项自主命题。统一对照 v0.17 的 144 条完整命题参考题干。旧版只见过这套数据的一部分。保留不及格的原答，以免只看成功案例。',
        '按常见题目和解答标签提取文本，去掉空白及部分标点，保留数据，计算连续四字符集合的交并比，列出最接近的一条。1 表示字符片段集合相同，另以规范化全文比较检查完全匹配。自动提取可能混入解答。文字差异不代表数学结构新颖，也无法排除其他题库或预训练材料重合。']
    groups={'new':range(1,5),'fresh':range(1,9),'logic17':range(7,13)}
    ds={g:paired(g) for g in groups}
    for v in ('v009','v015','v016','v017'):
        tab=['|组别|题号|最高交并比|参考任务|全文匹配|','|---|---:|---:|---|---|']
        exact=[];values=[]
        for g,numbers in groups.items():
            for i in numbers:
                out=stem(ds[g][v]['outputs'][i-1]['response'])
                seq=tokens(out)
                if not seq:
                    tab.append(f'|{g}|{i}|无可比题面|—|—|')
                    continue
                val,k=max((len(seq&t)/len(seq|t),j) for j,t in train.items())
                values.append((val,g,i,k))
                found=out in bank.values()
                if found:exact.append((g,i))
                tab.append(f'|{g}|{i}|{val:.3f}|{k}|{"是" if found else "否"}|')
        print(v,'usable',len(values),'exact',exact,'closest',max(values,default=None))
        lines+=['## '+tag(v),f'可比 {len(values)}/18 项，规范化全文完全匹配 {len(exact)} 项。','\n'.join(tab)]
    write('题干重合检查',lines)
if __name__=='__main__':screen()
