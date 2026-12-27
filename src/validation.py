"""Prepare Experiment 5 inputs on CPU before freezing or scoring held-out prompts."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

from data.scripts.problems import write_file
from data.scripts.prompts import render_question

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "experiments/5_validation_design.json"
FAMILIES = ("canonical_v1", "v4_with_v1_instruction")
LANGS = ("en", "id")
TASKS = {
    "a": {"operand_change", "operand_order_control", "same_answer_control"},
    "operation_last": {"operation_transfer", "operator_change", "same_operation_control"},
}


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def conditions(site, ablate):
    heads = site["heads"]
    singles = [("query_head_out", [h]) for h in heads]
    if ablate:
        controls = [("query_head_out", group) for sets in site["random_sets"].values() for group in sets]
        return singles + [("query_head_out", heads)] + controls
    return singles + [(c, []) for c in ("residual_post", "attention_out", "mlp_out")]


def check_sites(design, manifest, problems):
    expected = {(s["position"], s["layer"], s["pair_type"]): s["union"] for s in manifest["sites"]}
    for site in design["sites"]:
        heads = site["heads"]
        if expected.pop((site["position"], site["layer"], site["task"])) != heads:
            raise ValueError("Head set differs from discovery")
        controls = site["random_sets"]
        if set(controls) != {"1", str(len(heads))}:
            raise ValueError("Missing matched control size")
        for size, sets in controls.items():
            if len(set(map(tuple, sets))) != 4 or len(sets) != 4 or any(
                    g != sorted(set(g)) or len(g) != int(size) or set(g) & set(heads)
                    or not set(g) <= set(range(manifest["runtime"]["query_heads"])) for g in sets):
                raise ValueError("Invalid random head controls")
        if set(site["donors"]) != set(problems):
            raise ValueError("Incomplete donor assignments")
        for target, donor in site["donors"].items():
            t, d = problems[target], problems[donor]
            same = t["operation"] == d["operation"]
            valid = (same and set(t["operands"]).isdisjoint(d["operands"])) if site["position"] == "a" else (
                not same and t["operands"] == d["operands"])
            if not valid or d["answer"] == t["answer"]:
                raise ValueError(f"Invalid donor for {target}")
    if expected:
        raise ValueError("Missing discovery site")


def jobs(design, problems, pairs):
    for family in FAMILIES:
        for site in design["sites"]:
            position = site["position"]
            for pair in pairs:
                if pair["pair_type"] not in TASKS[position]:
                    continue
                for s, t in product(LANGS, repeat=2):
                    for component, heads in conditions(site, False):
                        yield dict(family=family, intervention="interchange", layer=site["layer"],
                                   position=position, component=component, heads=heads, pair_id=pair["pair_id"],
                                   source=pair["source_problem_id"], target=pair["target_problem_id"],
                                   source_language=s, target_language=t)
            for target, lang in product(problems, LANGS):
                for component, heads in conditions(site, True):
                    yield dict(family=family, intervention="resample", layer=site["layer"],
                               position=position, component=component, heads=heads, source=site["donors"][target],
                               target=target, source_language=lang, target_language=lang)
        for pair, s, t in product(pairs, LANGS, LANGS):
            yield dict(family=family, intervention="copy_control", layer=35, position="final",
                       component="residual_post", heads=[], pair_id=pair["pair_id"],
                       source=pair["source_problem_id"], target=pair["target_problem_id"],
                       source_language=s, target_language=t)


def render_prompt(templates, family, problem, lang):
    version = 1 if family == "canonical_v1" else 4
    template = templates[f"comparison_{problem['operation']}_v{version}"]
    if version == 4:
        instruction = {"en": "Answer with only the number.", "id": "Jawab hanya dengan angka."}[lang]
        template = dict(template, templates={lang: instruction + " " + template["templates"][lang]})
    text, spans = render_question(template, lang, problem)
    if spans["operation"][1] > spans["a"][0]:
        raise ValueError("Operation follows operand")
    return dict(family=family, problem_id=problem["problem_id"], language=lang, text=text,
                                     character_spans=spans, answer=problem["answer"])


def preflight(output):
    design_bytes = DESIGN.read_bytes()
    design = json.loads(design_bytes)
    for name, checksum in design["inputs"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Changed design input {name}")
    manifest_name, = (p for p in design["inputs"] if p.endswith("/candidate_manifest.json"))
    manifest = json.loads((ROOT / manifest_name).read_bytes())
    problems = {p["problem_id"]: p for p in rows(ROOT / "data/raw/problems.jsonl") if p["split"] == "heldout"}
    pairs = [p for p in rows(ROOT / "data/raw/pairs.jsonl") if p["split"] == "heldout"]
    check_sites(design, manifest, problems)
    groups = {p["group_id"] for p in problems.values()}
    for p in pairs:
        source, target = problems[p["source_problem_id"]], problems[p["target_problem_id"]]
        ref = problems[p["reference_problem_id"]] if p["reference_problem_id"] else None
        if (p["source_answer"], p["target_answer"], p["desired_answer"]) != (
                source["answer"], target["answer"], (ref or target)["answer"]):
            raise ValueError(f"Invalid labels for {p['pair_id']}")
        if p["pair_type"] == "operation_transfer" and (
                ref["operands"] != target["operands"] or ref["operation"] != source["operation"]
                or not set(source["operands"]).isdisjoint(target["operands"])):
            raise ValueError("Invalid transfer reference")
    bundles = Counter((p["source_problem_id"], problems[p["target_problem_id"]]["group_id"])
                      for p in pairs if p["pair_type"] == "operation_transfer")
    if (len(groups), len(problems), len(pairs), len(bundles)) != (13, 52, 344, 30) or set(bundles.values()) != {2}:
        raise ValueError("Held-out design coverage changed")

    templates = json.loads((ROOT / "data/raw/templates.json").read_bytes())
    prompts = {}
    for family, (pid, problem), lang in product(FAMILIES, problems.items(), LANGS):
        prompts[family, pid, lang] = render_prompt(templates, family, problem, lang)
    for row in rows(ROOT / "data/prompts/canonical/heldout.jsonl"):
        for role, (lang, column) in product(("source", "target"), (("en", "english"), ("id", "indo"))):
            prompt = prompts["canonical_v1", row[role + "_problem_id"], lang]
            field = role + "_" + column
            if (prompt["text"], prompt["character_spans"]) != (row[field], row["character_spans"][field]):
                raise ValueError("Canonical text or span mismatch")

    output.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    physical = set()
    by_site = Counter()
    hashes = {}
    for name, records in (("prompts", prompts.values()), ("jobs", jobs(design, problems, pairs))):
        lines = []
        for row in records:
            totals[row.get("intervention", "clean")] += 1
            if name == "jobs" and row["intervention"] != "copy_control":
                # Only identical full inputs and identical edits can share a job here.
                # Prefix and vector equivalence require separate checkpoint parity checks.
                key = (row["family"], row["layer"], row["position"], row["component"],
                       tuple(row["heads"]), row["source"], row["source_language"],
                       row["target"], row["target_language"])
                if key not in physical:
                    physical.add(key)
                    by_site[f"{row['family']}/L{row['layer']}/{row['position']}"] += 1
            lines.append(json.dumps(row, sort_keys=True, ensure_ascii=False))
        if len(lines) != len(set(lines)):
            raise ValueError(f"Duplicate {name}")
        payload = ("\n".join(lines) + "\n").encode()
        write_file(output / (name + ".jsonl"), payload, freeze=True)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    summary = dict(stage="preflight", design_sha256=hashlib.sha256(design_bytes).hexdigest(),
                   groups=len(groups), reversal_bundles=len(bundles), logical_counts=totals, sha256=hashes)
    summary["unique_full_input_edits"] = dict(by_site)
    write_file(output / "preflight.json", json.dumps(summary, indent=2).encode(), freeze=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/validation/preflight")
    print(json.dumps(preflight(parser.parse_args().output), indent=2))
