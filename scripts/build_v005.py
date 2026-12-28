"""Build data/v005 from configs/v005/instances.psv.

Writes bank.jsonl, tasks.jsonl, rejected.jsonl, train/validation splits and
manifest.json. Old versions are never touched.
"""
import json

import v005_data


def main():
    bank, train, valid, rejected, manifest = v005_data.write_all()
    print(f"bank {len(bank)} parents, train {len(train)}, validation {len(valid)}, "
          f"rejected {len(rejected)}")
    print(f"families {manifest['families']}, topics {manifest['topics']}, "
          f"levels {manifest['levels']}")
    print("tasks", json.dumps(manifest['tasks'], ensure_ascii=False))
    print("validation tasks", json.dumps(manifest['tasks_validation'], ensure_ascii=False))
    print("train sha", manifest['train_sha'][:16], "validation sha", manifest['validation_sha'][:16])


if __name__ == '__main__':
    main()
