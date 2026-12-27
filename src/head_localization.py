"""Experiment 2B: localize and compare discovery-selected query-head outputs."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from data.scripts.problems import write_file
from .answer_recovery import (Discovery, GroupResampling, LANGS, CONTROL_TYPES, csv_bytes, digest,
                              effect, validated_patches, file_digest, JSON_DECODER, verified_outputs,
                              mark_verified, component_jobs)

TASKS = ("operand_change", "operation_transfer")
RANK_RULE = ("At each qualifying site, rank eligible mean raw effect separately for EN→EN and ID→ID; "
             "nominate up to two strictly positive heads per language, lower head index breaks ties; "
             "freeze the union for follow-up.")
DIRECTIONS = tuple(product(LANGS, repeat=2))
CONTRASTS = {
    "id_within_minus_en_within": (("id", "id"), ("en", "en")),
    "cross_minus_within_target_en": (("id", "en"), ("en", "en")),
    "cross_minus_within_target_id": (("en", "id"), ("id", "id")),
}
METRICS = ("raw_effect", "recovery", "target_logit_change", "desired_hit", "source_copy",
           "target_retained", "other_digit", "non_digit", "desired_vs_source")


def patch_rows(discovery, patches, identity):
    """Recompute effects from the same clean target and target-language reference."""
    run_id, layer, position, component, head = identity
    rows = []
    floor = discovery.config["denominator_floor"]
    for pid, pair in discovery.pairs.items():
        source = discovery.problems[pair["source_problem_id"]]
        target = discovery.problems[pair["target_problem_id"]]
        desired = pair["desired_answer"]
        original = pair["target_answer"]
        donor = pair["source_answer"]
        for s, t in DIRECTIONS:
            scores = patches[pid, s, t]
            base, denominator = discovery.target_scores[pid, t]
            values = effect(scores, base, desired, original, discovery.digits, denominator, floor)
            copy = scores["prediction"] == discovery.digits[donor]
            if pair["pair_type"] == "operation_transfer" and copy:
                # These three numerical answers are distinct; keep outcome categories exclusive.
                values.update(outcome="source_copy", other_digit=0)
            rows.append(dict(parent_run_id=discovery.parent.name, intervention_run_id=run_id,
                             layer=layer, position=position, component=component, head=head,
                             **discovery.details[pid], source_problem_id=source["problem_id"],
                             target_problem_id=target["problem_id"], reference_problem_id=pair["reference_problem_id"],
                             source_operation=source["operation"], target_operation=target["operation"],
                             source_desired_position_match=source["operands"].index(donor) == target["operands"].index(desired)
                             if desired in target["operands"] else None,
                             target_operands_reversed=target["operands"][0] > target["operands"][1],
                             source_language=s, target_language=t, denominator=denominator,
                             source_copy=int(copy), desired_vs_source=scores["digit_logits"][desired]
                             - scores["digit_logits"][donor], **values))
    return rows


def read_shard(discovery, path, identity, hashes):
    data = path.read_bytes()
    hashes[path.name] = digest(data)
    return validated_patches(discovery, data, identity)


def verify_residual_inputs(discovery, selection):
    parent = discovery.config
    residual_files = {f"{site}-{layer:02}.jsonl" for site, layer in
                      product(parent["sites"], range(parent["layers"]))}
    if set(selection["shards"]) != residual_files:
        raise ValueError("Incomplete residual selection provenance")
    for name, expected in selection["shards"].items():
        if file_digest(discovery.parent / name) != expected:
            raise ValueError(f"Residual selection hash differs: {name}")


def validate_component_run(discovery, component_run):
    """Check the parent, the frozen branch selection and the chosen head sites."""
    config_path = component_run / "config.json"
    selection_path = component_run.parent / "selection.json"
    config_bytes, selection_bytes = config_path.read_bytes(), selection_path.read_bytes()
    config, selection = json.loads(config_bytes), json.loads(selection_bytes)
    run_id = component_run.name
    parent = discovery.config
    if (digest(json.dumps(config, sort_keys=True).encode())[:16] != run_id
            or config["parent_run_id"] != discovery.parent.name
            or config["selection_sha256"] != digest(selection_bytes)
            or config["denominator_floor"] != parent["denominator_floor"]
            or any(config["runtime"][k] != parent[k] for k in
                   ("model_id", "revision", "dtype", "attention_backend", "layers", "query_heads", "kv_heads"))
            or selection["parent_run_id"] != discovery.parent.name
            or selection["baseline_sha256"] != discovery.baseline_hash):
        raise ValueError("Component run disagrees with its parent or selection")
    hashes = {"config.json": digest(config_bytes), "../selection.json": digest(selection_bytes)}
    attention = []
    seen_sites = set()
    for candidate in selection["selected"]:
        layer, site, kind = (candidate[k] for k in ("layer", "position", "pair_type"))
        if (layer, site) in seen_sites or kind not in TASKS or kind != (
                "operation_transfer" if site == "operation_last" else "operand_change"):
            raise ValueError("Invalid branch selection site")
        seen_sites.add((layer, site))
        if site not in parent["sites"] or not 0 <= layer < parent["layers"]:
            raise ValueError("Branch selection site outside model")
        for component in ("attention_out", "mlp_out"):
            path = component_run / f"{site}-{layer:02}-{component}.jsonl"
            identity = run_id, layer, site, component, None
            patches = read_shard(discovery, path, identity, hashes)
            if component == "attention_out":
                # Match Experiment 2's iteration order and eligible four-direction selection.
                effects = []
                for (pid, _, t), scores in patches.items():
                    pair = discovery.pairs[pid]
                    if pair["pair_type"] == kind and discovery.eligibility[pid]:
                        desired, original = pair["desired_answer"], pair["target_answer"]
                        base = discovery.baseline[pair["target_problem_id"], t]["digit_logits"]
                        logits = scores["digit_logits"]
                        effects.append(logits[desired] - logits[original] - (base[desired] - base[original]))
                if len(effects) != candidate["eligible_pairs"] * 4:
                    raise ValueError("Branch selection cohort differs")
                if effects and mean(effects) > 0:
                    attention.append(dict(candidate, attention_effect=mean(effects)))
    expected = []
    for kind in TASKS:
        valid = [c for c in attention if c["pair_type"] == kind]
        if valid:
            expected.append(min(valid, key=lambda c: (-c["attention_effect"], c["layer"],
                                                       parent["sites"].index(c["position"]))))
    head_path = component_run / "head_selection.json"
    data = head_path.read_bytes()
    hashes[head_path.name] = digest(data)
    heads = json.loads(data)
    if len(heads) != len(expected) or any(
            {k: v for k, v in h.items() if k != "attention_effect"} !=
            {k: v for k, v in e.items() if k != "attention_effect"}
            or not math.isclose(h["attention_effect"], e["attention_effect"], rel_tol=1e-10, abs_tol=1e-10)
            for h, e in zip(heads, expected)):
        raise ValueError("Recorded head selection disagrees with the branch results")
    return config, heads, hashes


def strata(row):
    yield "all", "all"
    kind = row["pair_type"]
    if kind == "operand_change":
        yield "operation", row["source_operation"]
        yield "changed_operand", row["changed_operand"]
    if kind == "operation_transfer":
        yield "operation_direction", f'{row["source_operation"]}_to_{row["target_operation"]}'
        yield "position_match", "same" if row["source_desired_position_match"] else "different"
        yield "target_order", "descending" if row["target_operands_reversed"] else "ascending"


def cohort_groups(rows):
    """Each subgroup contains whole four-direction pair bundles."""
    groups = defaultdict(list)
    by_pair = defaultdict(dict)
    for r in rows:
        by_pair[r["pair_id"]][r["source_language"], r["target_language"]] = r
    for pair in by_pair.values():
        if set(pair) != set(DIRECTIONS):
            raise ValueError("Missing direction in subgroup")
        row = pair["en", "en"]
        for stratum, value in strata(row):
            for cohort in ("all", "eligible") if row["eligible"] else ("all",):
                groups[row["pair_type"], cohort, stratum, value].append(pair)
    return groups


def summarize_measurements(pairs, direction, comparison, resampling):
    """A comparison uses the same pair in both terms, with matched eligibility."""
    left = [pair[direction] for pair in pairs]
    right = [pair[comparison] for pair in pairs] if comparison else None
    measurements = {}
    for metric in METRICS:
        valid = [i for i, r in enumerate(left) if r[metric] is not None
                 and (right is None or right[i][metric] is not None)]
        values = np.array([left[i][metric] - right[i][metric] if right is not None else left[i][metric]
                           for i in valid], dtype=float)
        measurements[f"{metric}_count"] = len(valid)
        measurements[f"mean_{metric}"] = float(values.mean()) if len(values) else None
        if metric in ("raw_effect", "recovery"):
            measurements.update({f"{metric}_{k}": v for k, v in
                                 resampling.interval([left[i] for i in valid], values).items()})
        if metric == "recovery":
            # For ID→ID versus EN→EN, both normalization denominators must qualify.
            stable = [j for j, i in enumerate(valid) if left[i]["denominator"] > 1
                      and (right is None or right[i]["denominator"] > 1)]
            measurements["recovery_floor_1_count"] = len(stable)
            measurements["mean_recovery_floor_1"] = float(values[stable].mean()) if stable else None
            measurements["recovery_excluded"] = len(left) - len(valid) if left[0]["pair_type"] not in CONTROL_TYPES else 0
    return measurements


def summarize_head(rows, task, resampling):
    fields = ("parent_run_id", "intervention_run_id", "layer", "position", "head")
    identity = {k: rows[0][k] for k in fields}
    directions, contrasts = [], []
    for (kind, cohort, stratum, value), pairs in sorted(cohort_groups(rows).items()):
        base = dict(**identity, localization_task=task, pair_type=kind, cohort=cohort,
                    stratum=stratum, stratum_value=value, n=len(pairs),
                    source_groups=len({p["en", "en"]["source_group"] for p in pairs}),
                    target_groups=len({p["en", "en"]["target_group"] for p in pairs}))
        for s, t in DIRECTIONS:
            directions.append(dict(**base, source_language=s, target_language=t,
                                   **summarize_measurements(pairs, (s, t), None, resampling)))
        for name, (first, second) in CONTRASTS.items():
            contrasts.append(dict(**base, contrast=name, first_direction="->".join(first),
                                  second_direction="->".join(second),
                                  **summarize_measurements(pairs, first, second, resampling)))
    return directions, contrasts


def summarize_reversals(rows, task, resampling):
    """Compare paired target orders with the same donor and desired numerical answer."""
    bundles = defaultdict(dict)
    for row in rows:
        if row["pair_type"] != "operation_transfer":
            continue
        key = (row["source_problem_id"], row["target_group"], row["target_operation"],
               row["source_language"], row["target_language"])
        order = "descending" if row["target_operands_reversed"] else "ascending"
        if order in bundles[key]:
            raise ValueError("Duplicate target order in reversal bundle")
        bundles[key][order] = row
    groups = defaultdict(list)
    for key, bundle in bundles.items():
        if len(bundle) != 2:
            continue
        ascending, descending = bundle["ascending"], bundle["descending"]
        if ascending["desired_answer"] != descending["desired_answer"]:
            raise ValueError("Reversing target operands changed the desired answer")
        for cohort in ("all", "eligible") if ascending["eligible"] and descending["eligible"] else ("all",):
            groups[key[-2], key[-1], cohort].append(bundle)
    identity = {k: rows[0][k] for k in ("parent_run_id", "intervention_run_id", "layer", "position", "head")}
    result = []
    for (s, t, cohort), pairs in sorted(groups.items()):
        result.append(dict(**identity, localization_task=task, pair_type="operation_transfer",
                           source_language=s, target_language=t, cohort=cohort, n=len(pairs),
                           source_groups=len({p["ascending"]["source_group"] for p in pairs}),
                           target_groups=len({p["ascending"]["target_group"] for p in pairs}),
                           contrast="descending_minus_ascending",
                           both_desired_hits=sum(p["ascending"]["desired_hit"] and p["descending"]["desired_hit"]
                                                for p in pairs),
                           **summarize_measurements(pairs, "descending", "ascending", resampling)))
    return result


def rank_heads(directions, count, task):
    """Rank full-site eligible within-language effects using the predeclared rule."""
    primary = [r for r in directions if r["pair_type"] == task and r["cohort"] == "eligible"
               and r["stratum"] == "all" and r["source_language"] == r["target_language"]]
    ranked = {}
    for lang in LANGS:
        language_rows = [r for r in primary if r["target_language"] == lang]
        means = {r["head"]: r["mean_raw_effect"] for r in language_rows}
        if (len(language_rows) != count or set(means) != set(range(count))
                or any(v is None or not math.isfinite(v) for v in means.values())):
            raise ValueError(f"Incomplete eligible head effects for {lang}")
        order = sorted(means, key=lambda h: (-means[h], h))
        nominated = [h for h in order if means[h] > 0][:2]
        ranked[lang] = dict(order=order, means=means, nominated=nominated)
    en, ind = (set(ranked[lang]["nominated"]) for lang in LANGS)
    union, intersection = sorted(en | ind), sorted(en & ind)
    rankings = [dict(head=h, **{f"{lang}_{key}": value for lang in LANGS for key, value in
                               (("rank", ranked[lang]["order"].index(h) + 1),
                                ("mean_raw_effect", ranked[lang]["means"][h]),
                                ("nominated", h in ranked[lang]["nominated"]))},
                     nominated=h in union) for h in range(count)]
    return dict(rankings=rankings, en_nominated=ranked["en"]["nominated"],
                id_nominated=ranked["id"]["nominated"], intersection=intersection, union=union,
                intersection_over_union=len(intersection) / len(union) if union else None)


def run(parent, component_run, output=None, replicates=1000, seed=42):
    started = perf_counter()
    if replicates < 1:
        raise ValueError("Replicates must be positive")
    discovery = Discovery(parent)
    config = json.loads((component_run / "config.json").read_bytes())
    selection_path = component_run.parent / "selection.json"
    verify_residual_inputs(discovery, json.loads(selection_path.read_bytes()))
    inputs = [component_run / "config.json", component_run / "head_selection.json"]
    inputs.extend(p for p, _ in component_jobs(discovery, component_run.parent, component_run.name) if p.exists())
    hashes = {p.name: file_digest(p) for p in inputs}
    hashes["../selection.json"] = file_digest(selection_path)
    settings = dict(schema_version=2, json_decoder=JSON_DECODER, parent_run_id=parent.name, component_run_id=component_run.name,
                    baseline_sha256=discovery.baseline_hash, input_sha256=hashes,
                    runtime=config["runtime"], nomination_rule=RANK_RULE, seed=seed, replicates=replicates,
                    numpy_version=np.__version__, denominator_floor=discovery.config["denominator_floor"],
                    sensitivity_floor=1, analysis_sha256=digest(Path(__file__).read_bytes()),
                    shared_analysis_sha256=digest(Path(__file__).with_name("answer_recovery.py").read_bytes()))
    analysis_id = digest(json.dumps(settings, sort_keys=True).encode())[:16]
    output = (output or parent.parents[1] / "head_localization" / parent.name / component_run.name) / analysis_id
    output.mkdir(parents=True, exist_ok=True)
    if verified_outputs(output, analysis_id):
        print(f"Reused verified head localization in {perf_counter()-started:.2f}s. Results: {output}")
        return output
    _, sites, validated = validate_component_run(discovery, component_run)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        count = analyze_heads(discovery, component_run, sites, validated, settings, analysis_id, stage)
        if validated != hashes:
            raise ValueError("Component inventory changed or contains unexpected shards")
        files = {}
        for path in sorted(stage.iterdir()):
            files[path.name] = file_digest(path)
            path.replace(output / path.name)
        mark_verified(output, analysis_id, files)
    print(f"Validated {count:,} head-pair-direction rows in {perf_counter()-started:.2f}s. Results: {output}")
    return output


def analyze_heads(discovery, component_run, sites, hashes, settings, analysis_id, output):
    count = discovery.config["query_heads"]
    resampling = GroupResampling(discovery.groups, settings["seed"], settings["replicates"])
    directions, contrasts, reversals, rankings, manifest_sites = [], [], [], [], []
    example_count = 0
    with (output / "pair_effects.csv").open("w", newline="") as stream:
        writer = None
        for site in sites:
            layer, pos, task = site["layer"], site["position"], site["pair_type"]
            paths = [component_run / f"{pos}-{layer:02}-query_head_out-{h:02}.jsonl" for h in range(count)]
            missing = [p.name for p in paths if not p.exists()]
            site_manifest = dict(**site, expected_heads=count, missing_shards=missing,
                                 status="pending" if missing else "complete")
            manifest_sites.append(site_manifest)
            site_directions = []
            for head, path in enumerate(paths):
                if not path.exists():
                    continue
                identity = component_run.name, layer, pos, "query_head_out", head
                patches = read_shard(discovery, path, identity, hashes)
                rows = patch_rows(discovery, patches, identity)
                head_directions, head_contrasts = summarize_head(rows, task, resampling)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                example_count += len(rows)
                site_directions.extend(head_directions)
                contrasts.extend(head_contrasts)
                reversals.extend(summarize_reversals(rows, task, resampling))
            directions.extend(site_directions)
            if not missing:
                nomination = rank_heads(site_directions, count, task)
                site_manifest.update(nomination)
                rankings.extend(dict(parent_run_id=discovery.parent.name, intervention_run_id=component_run.name,
                                     layer=layer, position=pos, pair_type=task, **row)
                                for row in nomination["rankings"])
    write_file(output / "config.json", json.dumps(settings, indent=2).encode(), freeze=True)
    write_file(output / "coverage_summary.csv", csv_bytes(discovery.coverage_summary()))
    for filename, rows in (("head_directions.csv", directions),
                           ("head_contrasts.csv", contrasts), ("target_reversal_contrasts.csv", reversals),
                           ("head_rankings.csv", rankings)):
        if rows:
            write_file(output / filename, csv_bytes(rows))
    manifest = dict(**settings, analysis_id=analysis_id, complete=all(s["status"] == "complete" for s in manifest_sites),
                    sites=manifest_sites, validated_head_shards=example_count // len(discovery.expected))
    write_file(output / "candidate_manifest.json", json.dumps(manifest, indent=2).encode(), freeze=True)
    return example_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("component_run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.parent, args.component_run, args.output, args.replicates, args.seed)
