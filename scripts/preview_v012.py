"""Pair final texts without mixing historical outputs or disclosing model scratch text."""
from generate_v010 import DEST,NEW,ROOT,TRANSFER,probes
from check_v012 import load,matched
from evaluate_v010 import read

if __name__=='__main__':
    matched()
    hybrid=read(DEST/'hybrid.jsonl')
    page=['# TiGo 逐题原答对比','[复评标准](v0.12测评标准.md) · [试训报告](v0.12试训与对照.md)',
          '同一题先列提示，再列两版普通模式原答。旧题的第三份输出由规则、v0.09 和数学程序协作完成。新 8 题只比较两版直接输出。']
    for title,first,second,questions in [
        ('新测试',DEST/'transfer',DEST/'transfer',TRANSFER),
        ('旧小测',ROOT/'experiments/hunan_v005/probes',NEW/'probes',[r['prompt'] for r in probes()])]:
        page.append('## '+title)
        a=load(first/'v009_normal.json')['outputs']
        b=load(second/'v012_normal.json')['outputs']
        for n,(q,l,r) in enumerate(zip(questions,a,b),1):
            page+=['### '+title+' '+str(n),'~~~text\n'+q+'\n~~~']
            for label,item in [('v0.09',l),('v0.12',r)]:
                page+=[f'**{label}**　{item["seconds"]:.2f} 秒，'+('完成' if item['stopped'] else '中止'),
                       '~~~text\n'+item['response']+'\n~~~']
            if title=='旧小测':
                page+=['**协同输出**','~~~text\n'+hybrid[n-1]['response']+'\n~~~']
    (ROOT/'reports/v0.12逐题原答.md').write_text('\n\n'.join(page)+'\n','utf8')
