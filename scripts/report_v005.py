"""Emit data/v005/preview.md and print dataset statistics.

The preview is the human-auditable view: every parent with its stem, reference
answer, planted wrong solution and the named error. Token counts use the real
Qwen3 tokenizer so the 1024-token budget is measured, not estimated.
"""
import hashlib
import json
from collections import Counter

from tokenizers import Tokenizer

import v005_data as d

ROOT = d.ROOT
OUT = d.OUT
TOK = Tokenizer.from_file(str(ROOT / 'models/base/Qwen3-8B-bnb-4bit/tokenizer.json'))


def rows(path):
    return [json.loads(l) for l in path.read_text('utf8').splitlines()]


def tokens(messages):
    return sum(len(TOK.encode(m['content']).ids) for m in messages) + 3


def main():
    bank = rows(OUT / 'bank.jsonl')
    tasks = rows(OUT / 'tasks.jsonl')
    train = rows(ROOT / 'data/train/hunan_v005.jsonl')
    valid = rows(ROOT / 'data/validation/hunan_v005.jsonl')
    rejected = rows(OUT / 'rejected.jsonl')
    per_task = {k: [tokens(r['messages']) for r in train if r['task'] == k] for k in d.TASK_TYPES}
    lines = ['# v0.05 逐题预览', '',
             f'- 母题 {len(bank)}，构型 {len({b["kind"] for b in bank})}，候选任务 {len(tasks)}，'
             f'训练 {len(train)}，验证 {len(valid)}，拒收 {len(rejected)}',
             f'- 专题分布：{dict(Counter(b["topic"] for b in bank))}',
             f'- 难度分布：{dict(Counter(b["difficulty"] for b in bank))}',
             f'- 训练词元：合计 {sum(tokens(r["messages"]) for r in train)}，'
             f'单条最大 {max(tokens(r["messages"]) for r in train)}',
             f'- 各任务词元均值：' + '，'.join(f'{k} {sum(v) // len(v)}' for k, v in per_task.items()),
             '']
    for b in bank:
        lines += [f'## {b["id"]}（{b["split"]}｜难度 {b["difficulty"]}｜{b["topic"]}）', '',
                  '**题干**', '', b['stem'].replace('\n', '\n\n'), '',
                  '**参考结论**', '', b['answer'], '',
                  '**参考解法**', '', b['solution'].replace('\n', '\n\n'), '',
                  '**植入错误**', '', b['wrong_solution'].replace('\n', '\n\n'), '',
                  f'**错误类型**：{b["error"]}', '']
    (OUT / 'preview.md').write_bytes(('\n'.join(lines) + '\n').encode('utf8'))
    stats = dict(parents=len(bank), families=len({b['kind'] for b in bank}), tasks=len(tasks),
                 train=len(train), validation=len(valid), rejected=len(rejected),
                 train_tokens=sum(tokens(r['messages']) for r in train),
                 max_tokens=max(tokens(r['messages']) for r in train),
                 preview_sha=hashlib.sha256((OUT / 'preview.md').read_bytes()).hexdigest()[:16])
    print(json.dumps(stats, ensure_ascii=False))
    print('per task mean tokens', {k: sum(v) // len(v) for k, v in per_task.items()})


if __name__ == '__main__':
    main()
