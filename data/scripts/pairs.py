"""Build deterministic within-split counterfactuals from the frozen problems."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from itertools import permutations
from pathlib import Path

from problems import RAW, write_file


def problem_code(problem):
    a, b = problem["operands"]
    operation = {"max": "H", "min": "L"}[problem["operation"]]
    return f"{operation}{a}{b}"


def classify(s, t):
    a, b = s["operands"], t["operands"]
    same_op = s["operation"] == t["operation"]
    same_answer = s["answer"] == t["answer"]
    if same_op and a == b[::-1]:
        return "operand_order_control"
    if same_answer:
        return "same_answer_control"
    if same_op:
        if sum(x != y for x, y in zip(a, b)) == 1:
            return "operand_change"
        return "same_operation_control"
    if a == b:
        return "operator_change"
    if set(a).isdisjoint(b):
        return "operation_transfer"
    return None


def generate(raw):
    manifest = json.loads((raw / "split_manifest.json").read_text())
    payload = (raw / "problems.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["problems_sha256"]:
        raise ValueError("Problems differ from frozen manifest")
    problems = list(map(json.loads, payload.splitlines()))
    index = {(p["operation"], *p["operands"]): p for p in problems}
    rng = random.Random(manifest["seed"])
    rows = []
    for split in manifest["groups"]:
        buckets = defaultdict(lambda: defaultdict(list))
        for s, t in permutations([p for p in problems if p["split"] == split], 2):
            kind = classify(s, t)
            if not kind:
                continue
            a, b = t["operands"]
            targets = [t]
            if kind == "operation_transfer":
                if a > b:
                    continue
                targets.append(index[t["operation"], b, a])
            bundle = []
            for target in targets:
                op = s["operation"]
                ref = index[(op, *target["operands"])] if kind == "operation_transfer" else s
                desired = target["answer"] if kind.endswith("control") else ref["answer"]
                same = [x == y for x, y in zip(s["operands"], target["operands"])]
                changed = [f"operand_{i+1}" for i, equal in enumerate(same) if not equal]
                if op != target["operation"]:
                    changed.append("operation")
                bundle.append(dict(
                    pair_id=f"{problem_code(s)}-{problem_code(target)}", split=split,
                    pair_type=kind, source_problem_id=s["problem_id"],
                    target_problem_id=target["problem_id"],
                    reference_problem_id=None if kind.endswith("control") else ref["problem_id"],
                    source_answer=s["answer"], target_answer=target["answer"], desired_answer=desired,
                    changed_fields=changed, metadata=dict(same_operation=op == target["operation"],
                        same_operand_1=same[0], same_operand_2=same[1],
                        same_answer=s["answer"] == target["answer"])))
            strata = (s["operation"], s["metadata"]["correct_operand_index"],
                      tuple(bundle[0]["changed_fields"]))
            buckets[kind][strata].append(bundle)
        for kind, strata in buckets.items():
            for candidates in strata.values():
                rng.shuffle(candidates)
            count = 0
            while any(strata.values()) and (count < 60 or kind == "operator_change"):
                for candidates in strata.values():
                    if candidates and (count < 60 or kind == "operator_change"):
                        bundle = candidates.pop()
                        rows.extend(bundle)
                        count += len(bundle)
    write_file(raw / "pairs.jsonl", "".join(json.dumps(r) + "\n" for r in rows).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    generate(parser.parse_args().raw_dir)
