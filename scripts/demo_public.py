"""Standard-library-only example. Relationships are supplied by hand."""
from co19_math import build
import json
import sys

def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    task = dict(f=2, k=3, id='23001')
    plan = {'已知量':'长减去宽的倍数为正整数','长减去宽的几倍':'2','额外限制':'长大于宽','情境':'花圃'}
    item = build(task, 'D', plan)
    length, width = item['certificate']['dimensions']
    a, b, c = item['certificate']['equation']
    assert a * width ** 2 + b * width + c == 0
    assert length * width == -c and length > width > 0
    print('程序构造演示，关系由人工指定，没有调用模型。')
    print(json.dumps({k:item[k] for k in ['stem','solution','answer']},ensure_ascii=False,indent=2))
    print('PASS: dimensions, area and quadratic equation')

if __name__ == '__main__':
    main()
