r"""候选实验驱动器：构建数据 → 训练 → 重载 → 导出 → 24 条对照 → 计分。

所有产物都在两个可删目录内：
  experiments/candidates/<id>/       数据、训练记录、作答
  models/candidates/<id>/            适配器与 GGUF
另在 data/train|validation 下生成 hunan_cand_<id>.jsonl（清理脚本一并删除）。

用法：
  .\.venv\Scripts\python.exe -B -X utf8 scripts\cand_run.py <id> --spec <spec> [--epochs N] [--build-only]
"""
import argparse, hashlib, json, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
FROZEN = ROOT / 'data/v005/tasks.jsonl'
VALID = ROOT / 'data/validation/hunan_v005.jsonl'
CAND = ROOT / 'experiments/candidates'
MODELS = ROOT / 'models/candidates'
LOCK = CAND / '.gpu.lock'

STEP = {'line', 'raw', 'height', 'area', 'peak', 'verify', 'fix', 'chain'}


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text('utf8').splitlines() if line.strip()]


def dedupe_ids(rows):
    seen, out = {}, []
    for r in rows:
        i = r['id']
        if i in seen:
            seen[i] += 1
            r = dict(r, id=f'{i}#w{seen[i]}')
        else:
            seen[i] = 0
        out.append(r)
    return out


def build(spec, cid):
    rows = [r for r in load(FROZEN) if r['split'] == 'train']
    valid = load(VALID)
    if spec == 'base':
        pass
    elif spec == 'audit2':
        rows = rows + [r for r in rows if r['task'] == 'audit']
    elif spec == 'steps2':
        rows = rows + [r for r in rows if r['task'] in STEP]
    elif spec == 't1only':
        rows = [r for r in rows if r['kind'].startswith('parabola')]
    elif spec == 'nocompose':
        rows = [r for r in rows if r['task'] != 'compose']
    elif spec == 'chain3':
        chain = [r for r in rows if r['task'] == 'chain']
        rows = rows + chain + chain
    elif spec == 'audit2nocompose':
        rows = [r for r in rows if r['task'] != 'compose']
        rows = rows + [r for r in rows if r['task'] == 'audit']
    elif spec == 'noaudit':
        rows = [r for r in rows if r['task'] != 'audit']
    else:
        raise SystemExit(f'unknown spec {spec}')
    rows = dedupe_ids(rows)
    train_path = ROOT / f'data/train/hunan_cand_{cid}.jsonl'
    valid_path = ROOT / f'data/validation/hunan_cand_{cid}.jsonl'
    folder = CAND / cid
    folder.mkdir(parents=True, exist_ok=True)
    train_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf8')
    valid_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in valid), encoding='utf8')
    manifest = dict(train=len(rows), validation=len(valid),
                    train_sha=sha(train_path), validation_sha=sha(valid_path), spec=spec, id=cid)
    (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[{cid}] spec={spec} train={len(rows)} valid={len(valid)}', flush=True)
    return manifest, folder


def _holder_alive():
    try:
        pid = int(LOCK.read_text().split()[0])
    except Exception:
        return False
    try:
        return __import__('psutil').pid_exists(pid)
    except Exception:
        return True


def _done(folder, action):
    p = folder / (action + '.json')
    try:
        return p.exists() and json.loads(p.read_text('utf8')).get('complete')
    except Exception:
        return False


def acquire():
    CAND.mkdir(parents=True, exist_ok=True)
    waited = 0
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{os.getpid()} {time.time():.0f}'.encode())
            os.close(fd)
            return
        except FileExistsError:
            try:
                age = time.time() - LOCK.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > 300 or not _holder_alive():
                LOCK.unlink(missing_ok=True)
                continue
            time.sleep(15)
            waited += 15
            if waited % 60 == 0:
                print(f'等待 GPU 锁 {waited}s', flush=True)


def release():
    LOCK.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--spec', required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--build-only', action='store_true')
    a = ap.parse_args()
    _, folder = build(a.spec, a.id)
    for name in ('train.json', 'reload.json', 'export.json'):
        old = folder / name
        if old.exists():
            try:
                done = json.loads(old.read_text('utf8')).get('complete')
            except Exception:
                done = False
            if not done:
                old.rename(old.with_name(name + f'.partial-{int(time.time())}'))
    if a.build_only:
        return

    adapter = MODELS / a.id / 'adapter'
    folder.mkdir(parents=True, exist_ok=True)
    man = folder / 'manifest.json'
    import subprocess
    acquire()
    try:
        for cmd in (['train', str(a.epochs)], ['reload'], ['export']):
            if _done(folder, cmd[0]):
                print(f'[{a.id}] skip {cmd[0]} (already complete)', flush=True)
                continue
            r = subprocess.run([sys.executable, '-B', '-u', '-X', 'utf8', str(ROOT / 'scripts/cand_step.py'), a.id] + cmd,
                               cwd=ROOT, capture_output=True, text=True, encoding='utf8', errors='replace')
            (folder / f'step-{cmd[0]}.log').write_text((r.stdout or '') + '\\n[stderr]\\n' + (r.stderr or ''), encoding='utf8')
            if r.returncode != 0:
                raise SystemExit(f'step {cmd[0]} failed exit={r.returncode}: ' + (r.stderr or '')[-400:])

        gguf = sorted((MODELS / a.id).glob('*.gguf')) + sorted(adapter.glob('*.gguf'))
        if not gguf:
            raise SystemExit('导出后找不到 gguf')
        path = gguf[0]

        import compare_v003 as C
        from data_v004 import SYS
        C.ADAPTER = path
        dest = CAND / a.id / 'probes'
        dest.mkdir(parents=True, exist_ok=True)
        probe_file = dest / f'{a.id}_normal.json'
        need = True
        if probe_file.exists():
            try:
                need = len(json.loads(probe_file.read_text('utf8'))['outputs']) < 24
            except Exception:
                need = True
        if need:
            rows = [json.loads(l) for l in (ROOT / 'data/v005/probe.jsonl').read_text('utf8').splitlines()]
            C.benchmark(True, dest, None, False, label=a.id, system=SYS, modes=(False,),
                        custom=[r['prompt'] for r in rows])
        else:
            print(f'[{a.id}] skip eval (24 outputs already)', flush=True)

        import score_v005_probe as S
        probe = dest / f'{a.id}_normal.json'
        S.RUNS[a.id] = probe
        table, counts = S.score(a.id)
        line = S.summary_line(a.id, counts)
        print(f'[{a.id}] RESULT {line}', flush=True)
        (CAND / a.id / 'score.json').write_text(
            json.dumps(dict(summary=line, counts=counts, spec=a.spec, epochs=a.epochs),
                       ensure_ascii=False, indent=2, default=str), encoding='utf8')
    finally:
        release()


if __name__ == '__main__':
    main()
