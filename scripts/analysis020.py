"""Exploratory replay with no labels in the repair step. Never changes primary scores."""
from eval020 import *
from collections import Counter
from pathlib import Path
def dependent(p):
    # Only knowns dictated by the model's own goal in this closed menu.
    # Never fix the chosen source, target, or selected ratio for a length.
    r={**p}
    if '第二问' in p:
        r['补充量']={'求DE':'BC','求BC':'DE','求AD':'AB','求面积比':'无','求小面积':'大三角形面积'}[p['第二问']]
    return r
def check():
    report={}
    for route in ['D09','D20']:
        changes=[];lost=[];n=0;freq=Counter();sigs=Counter();alt=Counter();repeats=0
        first=[];passed=Counter()
        for j,t in enumerate(questions()):
            row=load(rawfile(route,t,1))
            p=json.loads(row['response'])
            r=evaluate_checked=assess(t,'D',p)
            assert evaluate_checked==row['result']
            if j>=100:
                follow=load(rawfile(route,t,2))
                r2=follow['result']
                alt['first']+=int(r['pass_math'])
                alt['second']+=int(r2['pass_math'])
                both=r['pass_math'] and r2['pass_math']
                alt['both']+=int(both)
                alt['different']+=int(both and r['sig']!=r2['sig'])
                alt['identical_fields']+=int(row['response']==follow['response'])
                continue
            if t['f']==1:
                wanted=t['ks'][0]
                freq['target']+=int(SIM.index(p['第二问'])==wanted)
                freq['directly_given']+=int(p['第二问'][1:] in p['相似比来源'].split('和') or p['第二问'][1:]==p['补充量'])
                freq['dependent_match']+=int(dependent(p)==p)
            if t['f']==2:
                sigs[p['已知量']+p.get('长减去宽的几倍','')]+=1
            p2=dependent(p)
            new=assess(t,'D',p2)
            n+=int(new['pass_math'])
            if not r['pass_math'] and new['pass_math']:changes.append(t['qid'])
            if r['pass_math'] and not new['pass_math']:lost.append(t['qid'])
            first.append((r['pass_math'],p))
            passed['a' if j%2==0 else 'b']+=int(r['pass_math'])
            if j%2==1 and first[-1][1]==first[-2][1]:repeats+=1
        report[route]=dict(projected=n,gain=changes,loss=lost,similarity=freq,rectangle=sigs,open=alt,paraphrases=passed,same_pair_plan=repeats)
        print(route,report[route])
    put(D/'replay.json',dump(dict(report=report,script=sha(Path(__file__).resolve()))))
if __name__=='__main__':check()
