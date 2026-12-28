"""Matched neutral prompt regression and two new diagnostics. The default uses ordinary mode."""
import argparse
import compare_v003 as runner
from data_v004 import SYS,ROOT

EXTRA=(
    '审题并给出必要的修正和依据。抛物线经过 A(-1,0)、B(5,0)、C(0,5)，P 为抛物线上横坐标 t 满足 0<t<2 的点。有人说△PAB面积的最大值为27，这个结论能否成立？若不能，只改一个不等号，使结论成立。',
    '请独立求解，给出简明的初中解法。已知 A(0,1)、B(0,5)，P 在抛物线 y=10-x² 上运动，横坐标满足 1≤x≤3。求△PAB的面积最大值及此时的P点坐标。'
)
DEST=ROOT/'experiments/hunan_v004/probes'
SUPPLEMENT=(
    '中考数学｜解答题｜难度 4/5｜考点：二次函数与斜弦面积最值。用三个整点确定抛物线。弦AB为斜弦，两端横坐标分别为-3和5，弧在弦的上方。先求解析式，再求开区间内动点与弦所成三角形的最大面积及动点坐标。只写完整题干和两个小问，不附答案或分析。',
    '中考数学｜解答题｜难度 3/5｜考点：二次函数与实际取值范围。以48米围栏靠墙为背景，墙长为46米，求矩形面积函数、可行范围和最大值。给出题目、答案和初中范围的解析。',
    '中考数学｜单选题｜考点：概率。袋中只有红球和蓝球，每球除颜色外完全相同。自行确定两种球的数量，使随机取一球恰好取到红球的概率为3/8，正确答案放在C项。给出四个互异选项和初中解法。',
    '用初中数学方法独立解答，不要重复题干。已知抛物线经过 A(-1,0)、B(3,0)、C(0,3) 三点，P 是该抛物线在第一象限内的一个动点。（1）求抛物线的解析式。（2）求△PBC面积的最大值及此时点P的坐标。写出两问的答案和解析。'
)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--group',choices=['v003','v004','both'],default='both')
    ap.add_argument('--thinking',action='store_true')
    ap.add_argument('--prompt')
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--supplement',action='store_true')
    group.add_argument('--solve-only',action='store_true')
    args=ap.parse_args()
    for label in ('v003','v004'):
        if args.group not in ('both',label):
            continue
        ver='v0.0'+label[-1]
        runner.ADAPTER=ROOT/f'models/adapters/TiGo-Math-ZK-8B-{ver}/TiGo-{ver}-f32.gguf'
        assert runner.ADAPTER.is_file()
        print(label,flush=True)
        dest=DEST/'supplement' if args.supplement else DEST
        custom=SUPPLEMENT if args.supplement else None
        if args.solve_only:
            dest=DEST/'fixed_solve'
            custom=SUPPLEMENT[-1:]
        runner.benchmark(True,dest,args.prompt,args.thinking,label=label,system=SYS,extra=EXTRA,modes=(args.thinking,),
                         custom=custom)
