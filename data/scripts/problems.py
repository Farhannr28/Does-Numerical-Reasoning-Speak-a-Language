"""Enumerate comparison problems and freeze the numerical split."""
import argparse
import hashlib
import json
import os
import random
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

RAW = Path(__file__).resolve().parents[1] / "raw"
# Unordered operand groups evaluated in the historical pilot at commit 0aac74e.
LEGACY_PILOT = {(0, 1), (1, 2), (1, 6), (2, 9), (3, 4), (3, 7),
                (3, 9), (4, 5), (4, 8), (4, 9), (5, 6), (8, 9)}


def write_file(path, payload, *, freeze=False):
    """Publish complete files, refusing to replace a different frozen manifest."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        if freeze:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != payload:
                    raise ValueError("Frozen manifest differs. Use --raw-dir for a new dataset version.")
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def spread_sample(groups, count, rng):
    """Sample across equal-sized slices of the distance-ranked candidates."""
    groups = sorted(groups)
    rng.shuffle(groups)
    groups.sort(key=lambda g: g[1] - g[0])
    return {rng.choice(groups[i * len(groups) // count:(i + 1) * len(groups) // count])
            for i in range(count)}


def generate(seed, raw):
    groups = set(combinations(range(10), 2))
    rng = random.Random(seed)
    heldout = spread_sample(groups - LEGACY_PILOT, 13, rng)
    pilot = spread_sample(groups - heldout, 5, rng)
    splits = {"pilot": pilot, "discovery": groups - heldout - pilot, "heldout": heldout}
    rows = []
    for split, members in splits.items():
        for lo, hi in sorted(members):
            for a, b in [(lo, hi), (hi, lo)]:
                for op, answer in [("min", lo), ("max", hi)]:
                    rows.append(dict(
                        problem_id=f"cmp_{op}_{a:02d}_{b:02d}", task="comparison",
                        group_id=f"{lo}-{hi}", split=split, operation=op,
                        operands=[a, b], answer=answer, metadata=dict(
                            operand_digits=[1, 1], answer_digits=1,
                            numerical_distance=hi-lo, correct_operand_index=[a, b].index(answer),
                            operand_order="ascending" if a < b else "descending")))
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    manifest = dict(schema_version=2, seed=seed, split_ratios=[10, 60, 30],
                    groups={s: sorted(gs) for s, gs in splits.items()},
                    legacy_pilot_excluded_from_heldout=sorted(LEGACY_PILOT),
                    problems_sha256=hashlib.sha256(payload).hexdigest())
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "split_manifest.json"
    contents = json.dumps(manifest, indent=2) + "\n"
    write_file(path, contents.encode(), freeze=True)
    write_file(raw / "problems.jsonl", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    args = parser.parse_args()
    generate(args.seed, args.raw_dir)
