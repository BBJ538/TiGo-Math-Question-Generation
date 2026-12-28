"""Ask for original wording with typed slots. No data uploaded."""
from teacher_v017 import client,OUT,sys
SLOTS={
'count':'两种商品，名称{u}和{v}，用量词“件”。单价分别为{a}元、{b}元，合计{n}件，共付{t}元，求各有多少件。',
'price':'两种商品，名称{u}和{v}，单价固定且都是正整数元，量词用“件”。第一次分别买{a}和{b}件，花{s}元，第二次分别买{c}和{d}件，花{t}元。求两种单价。',
'balls':'袋中只有{a}个{u}球和{b}个{v}球，颜色外完全相同，随机不放回取两球，问异色概率，留空____。{u}和{v}是颜色字，不要再加“色”字。',
'mean':'五个数为{a}，{b}，{b}，{c}，x。平均数为{b}，求x和中位数。每版中x均为最后一项。',
'axis':'已知二次函数{f}，先求对称轴，再求闭区间[{L},{R}]上的最小值及对应的自变量。{f}已包含y=，不用重复写。',
'sim':'在△ABC中，D在边AB上，E在边AC上，DE∥BC，AD={a}，DB={b}，BC={c}。先证明△ADE与△ABC相似，再求DE长。'}
def prompt(g):
    return ('为初中数学训练编写四种中文题干模板，语言简洁严谨，改变措辞和背景。各版都要完整保留下列条件、设问与花括号占位符，不得代入数字，不要答案、提示、题号或标题。'+SLOTS[g]+'只回复由四个题干字符串组成的JSON数组。')
def main():
    client.OUT=OUT
    for g in SLOTS:
        s=client.request('text_'+g,prompt(g),950)
        print(g,len(s))
if __name__=='__main__':
    try:main()
    except client.ConfigError as exc:sys.exit(str(exc))
