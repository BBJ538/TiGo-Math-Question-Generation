r"""对已完成的候选重新计分（不重跑推理、不训练）。"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import score_v005_probe as S


def main():
    for cid in sys.argv[1:]:
        probe = ROOT / 'experiments/candidates' / cid / 'probes' / f'{cid}_normal.json'
        if not probe.exists():
            print(f'{cid}: no probe')
            continue
        S.RUNS[cid] = probe
        table, counts = S.score(cid)
        line = S.summary_line(cid, counts)
        print(line, flush=True)
        (ROOT / 'experiments/candidates' / cid / 'score.json').write_text(
            json.dumps(dict(summary=line, counts=counts), ensure_ascii=False, indent=2, default=str),
            encoding='utf8')


if __name__ == '__main__':
    main()