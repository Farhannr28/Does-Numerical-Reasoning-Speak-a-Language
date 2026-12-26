"""Audit the two saved final-position shards, optionally checking block 26 on CUDA."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/discovery/residual/17597c2016b14019"
LANGS = ("en", "id")
OUTCOMES = ("desired", "source", "target", "other_digit", "non_digit")


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def audit(run):
    baseline = json.loads((run / "baseline.json").read_bytes())
    config = baseline["config"]
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16] != run.name:
        raise ValueError("Run directory and baseline configuration disagree")
    for path in (ROOT / "data/raw/pairs.jsonl", ROOT / "data/raw/split_manifest.json",
                 ROOT / "data/prompts/canonical/discovery.jsonl"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != config[path.name]:
            raise ValueError(f"Dataset differs from run: {path}")
    prompts = {(p["question"]["problem_id"], p["question"]["language"]): p
               for p in baseline["prompts"]}
    for lang in LANGS:
        values = [p for (_, language), p in prompts.items() if language == lang]
        correct = sum(p["prediction"] == p["digit_ids"][p["question"]["answer"]] for p in values)
        print(f"Unpatched {lang}: {correct}/{len(values)} unique prompts correct")
    problems = {p["problem_id"]: p for p in records(ROOT / "data/raw/problems.jsonl")
                if p["split"] == "discovery"}
    pairs = {p["pair_id"]: p for p in records(ROOT / "data/raw/pairs.jsonl")
             if p["split"] == "discovery" and p["pair_type"] == "operation_transfer"}
    expected = set(product(pairs, LANGS, LANGS))
    groups = defaultdict(Counter)
    eligible_rows = []
    for layer in (26, 35):
        seen = set()
        for row in records(run / f"final-{layer:02}.jsonl"):
            if row["pair_type"] != "operation_transfer":
                continue
            pid = row["pair_id"]
            s, t = row["source_language"], row["target_language"]
            key = pid, s, t
            if (key in seen or key not in expected or row["layer"] != layer
                    or row["position"] != "final" or row["run_id"] != run.name):
                raise ValueError(f"Unexpected or duplicate row: {key}")
            seen.add(key)
            pair = pairs[pid]
            ids = [pair[k + "_problem_id"] for k in ("source", "target", "reference")]
            src, tgt, ref = (problems[i] for i in ids)
            labels = [(max if p["operation"] == "max" else min)(p["operands"]) for p in (src, tgt, ref)]
            source, target, desired = labels
            if (ref["operands"] != tgt["operands"] or ref["operation"] != src["operation"]
                    or len(set(labels)) != 3 or any(row[k] != pair[k] for k in pair)
                    or labels != [row[k] for k in ("source_answer", "target_answer", "desired_answer")]):
                raise ValueError(f"Inconsistent transfer labels: {key}")
            eligible = all(prompts[i, lang]["prediction"] == prompts[i, lang]["digit_ids"][answer]
                           for i, answer in zip(ids, labels) for lang in LANGS)
            if eligible != row["eligible"]:
                raise ValueError(f"Inconsistent eligibility: {key}")
            if not eligible:
                continue
            digits = prompts[ids[1], t]["digit_ids"]
            prediction = row["patched"]["prediction"]
            outcome = dict(zip((digits[d] for d in labels), ("source", "target", "desired"))).get(
                prediction, "other_digit" if prediction in digits else "non_digit")
            match = src["operands"].index(source) == tgt["operands"].index(desired)
            for op, pos in (("all", "all"), (src["operation"], "same" if match else "different")):
                groups[layer, s, t, op, pos][outcome] += 1
            if layer == 26:
                eligible_rows.append((src["operation"], match, row))
        if seen != expected:
            raise ValueError(f"Incomplete block {layer}: missing {len(expected - seen)} rows")
    print("block src_lang tgt_lang source_op position_match n", *OUTCOMES)
    for key, counts in sorted(groups.items()):
        print(*key, sum(counts.values()), *(counts[k] for k in OUTCOMES))
    return baseline, eligible_rows


def check_gpu(baseline, eligible_rows):
    import torch
    from src.model import MODEL_ID, REVISION, load_model, load_tokenizer, runtime_metadata
    from src.questions import Question
    from src.residual import ResidualReplay, hooked_logits
    from src.tokenization import encode_question

    config = baseline["config"]
    if (config["model_id"], config["revision"], config["dtype"], config["attention_backend"],
        config["replay_version"]) != (MODEL_ID, REVISION, "torch.float32", "eager", 1):
        raise ValueError("Unsupported archive settings")
    model = load_model(config["seed"], force_fp32=True)
    print(runtime_metadata(model, config["seed"]))
    tokenizer = load_tokenizer()
    prompts = {}
    for p in baseline["prompts"]:
        q = Question(**p["question"])
        encoded = encode_question(tokenizer, q)
        if any(getattr(encoded, k) != p[k] for k in ("input_ids", "positions", "digit_ids")):
            raise ValueError(f"Tokenization differs for {q.problem_id}, {q.language}")
        prompts[q.problem_id, q.language] = encoded

    # Two pairs per stratum, selected by ID independently of patched predictions.
    strata = defaultdict(set)
    for op, match, row in eligible_rows:
        strata[op, match].add(row["pair_id"])
    if set(strata) != set(product(("min", "max"), (False, True))):
        raise ValueError("Sample lacks an eligible operation or position stratum")
    selected = {pid for ids in strata.values() for pid in sorted(ids)[:2]}
    rows = [r for _, _, r in eligible_rows if r["pair_id"] in selected]
    replay = ResidualReplay(model, prompts)
    for _ in range(27):
        replay.advance(config["batch_size"])
    tol = {k: baseline["parity"][k] for k in ("atol", "rtol")}
    failures = Counter()
    worst = 0.0
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        sources = [(r["source_problem_id"], r["source_language"]) for r in batch]
        targets = [(r["target_problem_id"], r["target_language"]) for r in batch]
        layer = model.model.layers[26]
        _, vectors = hooked_logits(model, tokenizer, [prompts[k] for k in sources], layer, "final")
        full, _ = hooked_logits(model, tokenizer, [prompts[k] for k in targets], layer, "final", vectors)
        replayed = replay.patch(sources, targets, "final")
        context = ", ".join(f"{r['pair_id']}/{r['source_language']}>{r['target_language']}" for r in batch)
        digits = prompts[targets[0]].digit_ids
        archived = full.new_tensor([r["patched"]["digit_logits"] for r in batch])
        comparisons = (
            ("full_vocab_replay_vs_full", replayed, full),
            ("digits_replay_vs_full", replayed[:, digits], full[:, digits]),
            ("digits_full_vs_archive", full[:, digits], archived),
            ("digits_replay_vs_archive", replayed[:, digits], archived),
        )
        for name, actual, expected in comparisons:
            mismatches = (~torch.isclose(actual, expected, **tol)).sum().item()
            if mismatches:
                failures[name] += mismatches
                print(f"{context} {name}: {mismatches}/{actual.numel()} outside tolerance")
        worst = max(worst, (replayed - full).abs().max().item())
        for r, fp, rp in zip(batch, full.argmax(-1).tolist(), replayed.argmax(-1).tolist()):
            ap = r["patched"]["prediction"]
            if not fp == rp == ap:
                failures["argmax"] += 1
                print(f"{r['pair_id']} {r['source_language']}>{r['target_language']}: "
                      f"full={fp}, replay={rp}, archive={ap}")
    print(f"Block 26: {len(rows)} interventions, max full-vocabulary error {worst:.6g}, "
          f"argmax disagreements {failures['argmax']}, tolerance {tol}")
    if failures:
        raise AssertionError(f"Block 26 parity failed. Mismatch counts: {dict(failures)}")
    print("Block 26 parity passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--gpu", action="store_true", help="also compare replay with full hooked forwards")
    args = parser.parse_args()
    baseline, eligible = audit(args.run)
    if args.gpu:
        check_gpu(baseline, eligible)
