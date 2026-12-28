r"""在独立进程里执行候选的单个动作（train / reload / export）。

每个动作一个全新进程，避免训练进程里残留的 8B 权重与导出时再次加载叠加导致
0xC0000005 / 1455。

用法：
  .\.venv\Scripts\python.exe -B -u -X utf8 scripts\cand_step.py <id> train [epochs]
  .\.venv\Scripts\python.exe -B -u -X utf8 scripts\cand_step.py <id> reload
  .\.venv\Scripts\python.exe -B -u -X utf8 scripts\cand_step.py <id> export
"""
import pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import verify_v005_qlora as V


def main():
    cid, action = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    folder = ROOT / 'experiments/candidates' / cid
    adapter = ROOT / 'models/candidates' / cid / 'adapter'
    adapter.parent.mkdir(parents=True, exist_ok=True)
    V.run(action, epochs, dataset=f'hunan_cand_{cid}', folder=folder,
          adapter=adapter, manifest_path=folder / 'manifest.json')


if __name__ == '__main__':
    main()
