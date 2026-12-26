"""Validate an Experiment 1 discovery run and freeze the Experiment 2 site selection."""
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean

from data.scripts.problems import write_file
from .residual import CANONICAL, LANGS, MANIFEST, ROOT, SITES, load_discovery


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline_index(parent):
    payload = json.loads((parent / "baseline.json").read_bytes())
    baseline = {(p["question"]["problem_id"], p["question"]["language"]): p for p in payload["prompts"]}
    if len(baseline) != len(payload["prompts"]):
        raise ValueError("Duplicate baseline prompt")
    return payload["config"], baseline


def eligible(pair, baseline):
    for field in ("source_problem_id", "target_problem_id", "reference_problem_id"):
        if pair[field] is None:
            continue
        for lang in LANGS:
            p = baseline[pair[field], lang]
            if p["prediction"] != p["digit_ids"][p["question"]["answer"]]:
                return False
    return True


def select(parent: Path, destination: Path):
    config, baseline = baseline_index(parent)
    unique, pairs = load_discovery()
    if baseline.keys() != unique.keys() or any(
        baseline[k]["question"]["answer"] != q.answer or baseline[k]["question"]["text"] != q.text
        for k, q in unique.items()
    ):
        raise ValueError("Parent baseline differs from canonical discovery")
    for path in (CANONICAL / "discovery.jsonl", MANIFEST, ROOT / "data/raw/pairs.jsonl"):
        if config[path.name] != digest(path.read_bytes()):
            raise ValueError(f"Parent dataset hash differs for {path.name}")
    if digest(json.dumps(config, sort_keys=True).encode())[:16] != parent.name:
        raise ValueError("Parent configuration hash differs from directory name")
    by_id = {p["pair_id"]: p for p in pairs}
    eligibility = {pid: eligible(p, baseline) for pid, p in by_id.items()}
    expected = set(product(by_id, LANGS, LANGS))
    ranking, selected = [], []
    hashes = {}
    for site in SITES:
        kind = "operation_transfer" if site == "operation_last" else "operand_change"
        candidates = []
        for layer in range(config["layers"]):
            path = parent / f"{site}-{layer:02}.jsonl"
            data = path.read_bytes()
            hashes[path.name] = digest(data)
            seen, effects = set(), []
            for line in data.splitlines():
                r = json.loads(line)
                key = r["pair_id"], r["source_language"], r["target_language"]
                p = by_id[key[0]]
                if (key in seen or r["run_id"] != parent.name or r["layer"] != layer
                        or r["position"] != site or r["eligible"] != eligibility[key[0]]
                        or any(r[f] != p[f] for f in ("split", "pair_type", "source_problem_id",
                               "target_problem_id", "reference_problem_id", "desired_answer",
                               "source_answer", "target_answer"))):
                    raise ValueError(f"Inconsistent row in {path}: {key}")
                seen.add(key)
                if r["eligible"] and r["pair_type"] == kind:
                    desired, target = p["desired_answer"], p["target_answer"]
                    before = baseline[p["target_problem_id"], key[2]]["digit_logits"]
                    after = r["patched"]["digit_logits"]
                    raw = (after[desired] - before[desired]) - (after[target] - before[target])
                    if not math.isfinite(raw) or not math.isclose(raw, r["raw_effect"], abs_tol=1e-10):
                        raise ValueError(f"Invalid selection effect in {path}: {key}")
                    effects.append(r["raw_effect"])
            if seen != expected:
                raise ValueError(f"Incomplete pair-direction coverage in {path}")
            row = dict(layer=layer, position=site, pair_type=kind, eligible_pairs=len(effects)//4,
                       mean_raw_effect=mean(effects) if effects else None)
            ranking.append(row)
            if effects and row["mean_raw_effect"] > 0 and (site != "final" or layer < config["layers"] - 1):
                candidates.append(row)
        selected.extend(sorted(candidates, key=lambda r: (-r["mean_raw_effect"], r["layer"]))[:2])
    selection = dict(schema_version=1, parent_run_id=parent.name,
                     baseline_sha256=digest((parent / "baseline.json").read_bytes()), shards=hashes,
                     rule="Top two positive eligible mean raw effects per position; equal weight per pair and direction; lower layer breaks ties; exclude last-block final position.",
                     head_rule="Strongest positive eligible attention mean per pair type among selected sites; ties by lower layer then canonical position order.",
                     ranking=ranking, selected=selected)
    destination.mkdir(parents=True, exist_ok=True)
    write_file(destination / "selection.json", (json.dumps(selection, indent=2) + "\n").encode(), freeze=True)
    return selection
