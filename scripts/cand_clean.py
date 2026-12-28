r"""清理候选实验：删除数据、训练记录、作答、适配器与 GGUF，不留残余。

用法：
  .\.venv\Scripts\python.exe -B -X utf8 scripts\cand_clean.py <id> [<id> ...]
  .\.venv\Scripts\python.exe -B -X utf8 scripts\cand_clean.py --all
"""
import argparse, shutil, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def remove(path):
    p = pathlib.Path(path)
    if p.is_dir():
        shutil.rmtree(p)
        print('rmdir ', p.relative_to(ROOT))
    elif p.exists():
        p.unlink()
        print('rm    ', p.relative_to(ROOT))


def clean(cid):
    remove(ROOT / 'experiments/candidates' / cid)
    remove(ROOT / 'models/candidates' / cid)
    remove(ROOT / f'data/train/hunan_cand_{cid}.jsonl')
    remove(ROOT / f'data/validation/hunan_cand_{cid}.jsonl')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ids', nargs='*')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    base = ROOT / 'experiments/candidates'
    ids = a.ids
    if a.all and base.exists():
        ids = [p.name for p in base.iterdir() if p.is_dir()]
    if not ids:
        raise SystemExit('没有指定候选；用 <id> 或 --all')
    for cid in ids:
        clean(cid)
    print('done', len(ids))


if __name__ == '__main__':
    main()
