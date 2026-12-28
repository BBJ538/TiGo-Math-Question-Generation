r"""串行跑完所有候选：每个候选一个独立进程，跑完再起下一个。

8 GB 显卡/内存的机器无法并行加载多个 8B 训练进程（会 0xC0000005 / 1455），
因此这里强制串行，进程隔离避免显存与内存残留。

用法：
  .\.venv\Scripts\python.exe -B -u -X utf8 scripts\cand_sweep.py
  .\.venv\Scripts\python.exe -B -u -X utf8 scripts\cand_sweep.py nocompose audit2
"""
import json, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = [('c_nocompose', 'nocompose'), ('c_steps2', 'steps2'), ('c_audit2', 'audit2'),
        ('c_t1only', 't1only'), ('c_chain3', 'chain3'), ('c_noaudit', 'noaudit')]


def main():
    only = sys.argv[1:]
    plan = [x for x in PLAN if not only or x[1] in only]
    log = ROOT / 'experiments/candidates/sweep.log'
    for cid, spec in plan:
        start = time.time()
        line = f'=== {cid} ({spec}) start {time.strftime("%H:%M:%S")}'
        print(line, flush=True)
        with log.open('a', encoding='utf8') as fh:
            fh.write(line + '\n')
        proc = subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8',
                               str(ROOT / 'scripts/cand_run.py'), cid, '--spec', spec],
                              cwd=ROOT, capture_output=True, text=True, encoding='utf8', errors='replace')
        tail = (proc.stdout or '').strip().splitlines()[-2:]
        err = (proc.stderr or '').strip().splitlines()[-2:]
        summary = [l for l in (proc.stdout or '').splitlines() if 'RESULT' in l]
        done = summary[-1] if summary else f'FAILED exit={proc.returncode} {err}'
        took = round(time.time() - start)
        with log.open('a', encoding='utf8') as fh:
            fh.write(f'{done}\n--- {cid} took {took}s\n')
        print(f'{done} [{took}s]', flush=True)
        (ROOT / f'experiments/candidates/{cid}/run.log').write_text(
            (proc.stdout or '') + '\n[stderr]\n' + (proc.stderr or ''), encoding='utf8')
    print('SWEEP DONE', flush=True)


if __name__ == '__main__':
    main()
