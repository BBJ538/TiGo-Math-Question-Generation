"""Combine recorded local reading grades with executable contract checks."""
from co19 import *
import re
from co19_math import build
def norm(s):return re.sub(r'\s+','',s)
def grade(t,r):
    i=t['id'];n=r['attempt'];g=r['group'];b=r['math'];out=r['output']
    if g=='A':
        ids=[x['id'] for x in tasks() if n==1 or 'A'+x['id'] in load(DATA/'retry.json')]
        notes=(DATA/f'A{n}.txt').read_text('utf8').strip().splitlines()
        assert len(ids)==len(notes)
        code,desc=notes[ids.index(i)].split(' ',1)
        assert code in ['S','M','R','T','P']
        assert out['stopped'] or code!='P'
        return code,desc
    if not out['stopped']:return 'R','截断或重复'
    if g=='B':
        original=b['item']['stem']
        if norm(original)==norm(out['response']):return 'P','照录草稿'
        return load(DATA/f'B{n}.json')[i]
    if 'error' in b:return 'X',b['error']
    return 'P','条件匹配，通过数学复算'
def retries():
    fail={}
    for g in 'ABCD':
        for t in tasks():
            i=t['id']
            row=load(path(g,i,1))
            code,desc=grade(t,row)
            if code!='P':
                fail[g+i]=dict(S='题干数据或设问不满足要求，请核对题目是否有唯一合法答案',M='解法关键等式或结论错误，请重新计算，检查答案与解析是否一致',R='回答未完整结束，请避免重复，精简表达',T='遗漏或改变了原要求中的设问或条件，请逐项核对',X=desc)[code]
    put(DATA/'retry.json',dump(fail))
    print({g:sum(k.startswith(g) for k in fail) for g in 'ABCD'})
if __name__=='__main__':retries()
