"""Independent v0.14 QLoRA and paired single-shot measurements."""
import json,sys,subprocess
from experiment_v013 import ROOT,FRESH,AD as OLD_AD
from generate_v010 import ADAPTERS,MODEL,TRANSFER,probes,ll,SYS
from import_v013 import put
OUT=ROOT/'data/v014'
RUN=ROOT/'experiments/hunan_v014'
AD=ROOT/'models/adapters/TiGo-Math-ZK-8B-v0.14'
MODELS=dict(v009=ADAPTERS['v009'],v012=MODEL,v013=OLD_AD/'TiGo-v0.13-f32.gguf',v014=AD/'TiGo-v0.14-f32.gguf')
NEW=[
'只写一道初中应用题的题干。以参观展览为情境，给出成人票和学生票各自的单价、售出总票数和总收入，求两种票各卖多少张。答案必须是两个不同的正整数，不要透露答案。',
'请命制一道统计填空题。给出恰好五个不同的正整数，其中一个用未知数表示。给出平均数，要求填写未知数。请留出空位，附答案并代回验算。',
'设计一道求两次抽取结果的概率题。袋内只有两种颜色的球，每种至少2个，两种数量不相等。不放回连续抽两球，求颜色不同的概率。自定数据，写出完整题目、答案和推导。',
'请设计一道长方形面积最大值的解答题，已知周长，要求长和宽均为正整数，且长严格大于宽。自行选择周长，给出题干、最大面积和取得时的长宽，并说明理由。',
'检查这道题能否成立。小卖部一瓶水和一盒酸奶共9元，两瓶水和三盒酸奶共22元，两种单价均为正整数。小华说水4元，酸奶5元。请检验这个答案，若有错误请改正并代入两个条件核对。',
'审查并修正下面的解析。甲、乙两枚均匀的六面骰子各掷一次，求点数和为5的概率。小林说有(1,4)、(2,3)两种，所以概率为2/36。指出具体错因并重算。',
'判断以下命题是否满足设计目标并说明理由。要求有唯一众数，且平均数恰好等于中位数。给出的五个数是2，3，3，4，8。若不符合，只替换最后一个数为另一个正整数，使目标成立，复算三项统计量。',
'独立解答并检查可行性。甲乙两种包裹每件分别重3千克和5千克，共有12件，总重47千克。问这批包裹可能存在吗？如不可能，请只把总重增加1千克，求新的件数分配，并验算。']
GROUPS=dict(new=NEW,fresh=FRESH,transfer=TRANSFER,probes=[r['prompt'] for r in probes()])
def freeze():
    put(OUT/'new.json',json.dumps(NEW,ensure_ascii=False,indent=2))
def test(label,group):
    ll.ADAPTER=MODELS[label]
    ll.benchmark(True,RUN/group,label=label,system=SYS,modes=(False,),custom=GROUPS[group])
if __name__=='__main__':
    freeze()
    action=sys.argv[1]
    if action=='base':
        for label in list(MODELS)[:-1]:test(label,'new')
    elif action=='ask':
        ll.ADAPTER=MODELS['v014']
        ll.benchmark(True,RUN/'ask',single=sys.argv[2],label='v014',system=SYS)
    elif action in ('train','reload','export'):
        from verify_v005_qlora import run
        run(action,1,dataset='hunan_v014',folder=RUN,adapter=AD,manifest_path=OUT/'manifest.json')
    elif action=='test':
        for g in GROUPS:test('v014',g)
    elif action=='all':
        for a in ('train','reload','export','test'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,a],cwd=ROOT,check=True)
    else:raise ValueError(action)
