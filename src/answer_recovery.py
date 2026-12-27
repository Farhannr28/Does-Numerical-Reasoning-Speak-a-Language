"""Experiment 3: matched cross-language contrasts from completed discovery interventions."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from itertools import product
from operator import itemgetter
from pathlib import Path
from time import perf_counter

import numpy as np

try:
    import orjson
except ImportError:
    load_record = json.loads
    def dump_record(value):
        return json.dumps(value, separators=(",", ":")).encode()

    JSON_DECODER = "stdlib"
else:
    load_record = orjson.loads
    dump_record = orjson.dumps
    JSON_DECODER = "orjson-" + orjson.__version__

from data.scripts.problems import write_file
from .questions import load_questions

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
CANONICAL = ROOT / "data/prompts/canonical/discovery.jsonl"
LANGS = ("en", "id")
ANSWER_TYPES = ("operand_change", "operator_change")
CONTROL_TYPES = ("same_operation_control", "same_answer_control", "operand_order_control")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verified_outputs(directory, snapshot):
    """A complete run is reusable only while its inputs and published outputs match."""
    try:
        marker = load_record((directory / "verified_outputs.json").read_bytes())
        files = marker["files"]
        return (marker["snapshot"] == snapshot and files
                and marker["files_sha256"] == digest(dump_record(files))
                and all(file_digest(directory / name) == checksum for name, checksum in files.items()))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def mark_verified(directory, snapshot, files):
    marker = dict(snapshot=snapshot, files=files, files_sha256=digest(dump_record(files)))
    write_file(directory / "verified_outputs.json", dump_record(marker))


def read_jsonl(payload):
    return map(load_record, payload.splitlines())


def indexed(rows, field):
    index = {}
    for row in rows:
        key = row[field]
        if key in index:
            raise ValueError(f"Duplicate {field}: {key}")
        index[key] = row
    return index


def csv_bytes(rows):
    stream = io.StringIO()
    fields = tuple(rows[0])
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(map(itemgetter(*fields), rows))
    return stream.getvalue().encode()


def check_scores(scores, digits):
    values = scores["digit_logits"]
    prediction = scores["prediction"]
    if type(prediction) is not int or prediction < 0 or len(values) != 10 or not all(map(math.isfinite, values)):
        raise ValueError("Invalid digit logits")
    if prediction in digits and values[digits.index(prediction)] != max(values):
        raise ValueError("Prediction disagrees with digit logits")


class Discovery:
    """Validated parent data and shared pair-level quantities, loaded once."""

    def __init__(self, parent):
        self.parent = parent
        self.baseline_bytes = (parent / "baseline.json").read_bytes()
        self.baseline_hash = digest(self.baseline_bytes)
        payload = json.loads(self.baseline_bytes)
        self.config = payload["config"]
        if digest(json.dumps(self.config, sort_keys=True).encode())[:16] != parent.name:
            raise ValueError("Parent run ID disagrees with configuration")
        for path in (CANONICAL, DATA / "pairs.jsonl", DATA / "split_manifest.json"):
            if digest(path.read_bytes()) != self.config[path.name]:
                raise ValueError(f"Dataset hash differs: {path}")
        manifest = json.loads((DATA / "split_manifest.json").read_bytes())
        problems_bytes = (DATA / "problems.jsonl").read_bytes()
        if digest(problems_bytes) != manifest["problems_sha256"]:
            raise ValueError("Problems differ from split manifest")
        self.groups = [f"{a}-{b}" for a, b in manifest["groups"]["discovery"]]
        problems = indexed((p for p in read_jsonl(problems_bytes) if p["split"] == "discovery"),
                           "problem_id")
        self.problems = problems
        for p in problems.values():
            a, b = p["operands"]
            group = f"{min(a,b)}-{max(a,b)}"
            if (a == b or not (0 <= a <= 9 and 0 <= b <= 9)
                    or p["operation"] not in ("min", "max")
                    or p["answer"] != (max if p["operation"] == "max" else min)(a, b)
                    or p["group_id"] != group or group not in self.groups):
                raise ValueError(f"Invalid discovery problem: {p}")
        questions = {}
        for q in load_questions(CANONICAL, "discovery"):
            key = q.problem_id, q.language
            previous = questions.setdefault(key, q)
            if (previous.text, previous.answer, previous.character_spans) != (q.text, q.answer, q.character_spans):
                raise ValueError(f"Inconsistent canonical prompt: {key}")
        self.baseline = {}
        self.digits = payload["prompts"][0]["digit_ids"]
        if len(set(self.digits)) != 10 or len(self.digits) != 10:
            raise ValueError("Invalid digit IDs")
        for p in payload["prompts"]:
            q = p["question"]
            key = q["problem_id"], q["language"]
            if key in self.baseline or key not in questions:
                raise ValueError(f"Unexpected baseline prompt: {key}")
            expected = questions[key]
            if (q["text"] != expected.text or q["template_id"] != expected.template_id
                    or q["character_spans"] != expected.character_spans
                    or q["answer"] != expected.answer or q["answer"] != problems[key[0]]["answer"]
                    or p["digit_ids"] != self.digits):
                raise ValueError(f"Baseline differs from canonical prompt: {key}")
            check_scores(p, self.digits)
            self.baseline[key] = p
        if self.baseline.keys() != questions.keys():
            raise ValueError("Missing baseline prompts")
        self.pairs = indexed((p for p in read_jsonl((DATA / "pairs.jsonl").read_bytes())
                              if p["split"] == "discovery"), "pair_id")
        canonical = indexed(read_jsonl(CANONICAL.read_bytes()), "pair_id")
        if self.pairs.keys() != canonical.keys():
            raise ValueError("Canonical and raw pair IDs differ")
        self.eligibility = {}
        self.details = {}
        self.coverage = []
        for pid, pair in self.pairs.items():
            row = canonical[pid]
            for field in ("source_problem_id", "target_problem_id", "source_answer", "target_answer", "desired_answer"):
                if pair[field] != row[field]:
                    raise ValueError(f"Canonical pair differs: {pid}, {field}")
            pair["prompt_id"] = row["prompt_id"]
            s, t = (problems[pair[f"{role}_problem_id"]] for role in ("source", "target"))
            ref_id = pair["reference_problem_id"]
            ref = problems[ref_id] if ref_id else None
            kind = pair["pair_type"]
            changed = [i for i in range(2) if s["operands"][i] != t["operands"][i]]
            if (pair["source_answer"] != s["answer"] or pair["target_answer"] != t["answer"]
                    or pair["desired_answer"] != (ref["answer"] if ref else t["answer"])):
                raise ValueError(f"Invalid labels: {pid}")
            if kind in ANSWER_TYPES and (ref_id != s["problem_id"] or s["answer"] == t["answer"]
                    or (kind == "operand_change" and (s["operation"] != t["operation"] or len(changed) != 1))
                    or (kind == "operator_change" and (s["operation"] == t["operation"] or changed))):
                raise ValueError(f"Invalid answer-recovery pair: {pid}")
            if kind in CONTROL_TYPES and ref is not None:
                raise ValueError(f"Unexpected control reference: {pid}")
            if ((kind == "same_answer_control" and s["answer"] != t["answer"])
                    or (kind == "operand_order_control" and
                        (s["operation"] != t["operation"] or s["operands"] != t["operands"][::-1]))
                    or (kind == "same_operation_control" and
                        (s["operation"] != t["operation"] or s["answer"] == t["answer"] or len(changed) != 2))
                    or (kind == "operation_transfer" and
                        (not ref or ref["operation"] != s["operation"] or ref["operands"] != t["operands"]
                         or s["operation"] == t["operation"] or not set(s["operands"]).isdisjoint(t["operands"])
                         or len({s["answer"], t["answer"], ref["answer"]}) != 3))
                    or kind not in ANSWER_TYPES + CONTROL_TYPES + ("operation_transfer",)):
                raise ValueError(f"Invalid pair constraints: {pid}")
            correctness = {}
            for role, problem in (("source", s), ("target", t), ("reference", ref)):
                for lang in LANGS:
                    if problem:
                        p = self.baseline[problem["problem_id"], lang]
                        correctness[f"{role}_{lang}_correct"] = p["prediction"] == self.digits[problem["answer"]]
                    else:
                        correctness[f"{role}_{lang}_correct"] = None
            eligible = all(v for v in correctness.values() if v is not None)
            self.eligibility[pid] = eligible
            details = dict(pair_id=pid, pair_type=kind, source_group=s["group_id"], target_group=t["group_id"],
                           changed_operand=("a", "b")[changed[0]] if len(changed) == 1 else "",
                           source_answer=s["answer"], target_answer=t["answer"],
                           desired_answer=pair["desired_answer"], eligible=eligible)
            self.details[pid] = details
            self.coverage.append(dict(**details, **correctness))
        self.expected = set(product(self.pairs, LANGS, LANGS))
        self.target_scores = {}
        for pid, pair in self.pairs.items():
            desired, target = pair["desired_answer"], pair["target_answer"]
            for lang in LANGS:
                base = self.baseline[pair["target_problem_id"], lang]["digit_logits"]
                denominator = None
                if desired != target:
                    ref = self.baseline[pair["reference_problem_id"], lang]["digit_logits"]
                    denominator = ref[desired] - ref[target] - (base[desired] - base[target])
                self.target_scores[pid, lang] = base, denominator

    def coverage_summary(self):
        summary = []
        by_kind = defaultdict(list)
        for row in self.coverage:
            by_kind[row["pair_type"]].append(row)
        for kind, rows in sorted(by_kind.items()):
            record = dict(pair_type=kind, pairs=len(rows), eligible_pairs=sum(r["eligible"] for r in rows))
            for role, lang in product(("source", "target", "reference"), LANGS):
                values = [r[f"{role}_{lang}_correct"] for r in rows if r[f"{role}_{lang}_correct"] is not None]
                record[f"{role}_{lang}_correct"] = sum(values)
                record[f"{role}_{lang}_count"] = len(values)
            summary.append(record)
        return summary

def effect(scores, base, desired, target, digits, denominator, floor):
    logits = scores["digit_logits"]
    prediction = scores["prediction"]
    raw = None if desired == target else (
        logits[desired] - base[desired] - (logits[target] - base[target]))
    recovery = raw / denominator if raw is not None and denominator > floor else None
    outcome = ("desired" if desired != target and prediction == digits[desired]
               else "target" if prediction == digits[target]
               else "other_digit" if prediction in digits else "non_digit")
    return dict(raw_effect=raw, recovery=recovery, target_logit_change=logits[target] - base[target],
                desired_hit=int(prediction == digits[desired]), target_retained=int(prediction == digits[target]),
                other_digit=int(outcome == "other_digit"), non_digit=int(outcome == "non_digit"),
                prediction=prediction, outcome=outcome)


METRICS = ("raw_effect", "recovery", "target_logit_change", "desired_hit", "target_retained",
           "other_digit", "non_digit")


SUMMARY_COLUMNS = {metric: tuple(f"{mode}_{metric}" for mode in ("within", "cross", "gap"))
                   for metric in METRICS}


def validated_patches(discovery, payload, identity):
    """Check every pair-direction record before any downstream analysis."""
    rows = {}
    parent = discovery.parent.name
    run_id, layer, position, component, head = identity
    for row in read_jsonl(payload):
        pid, s, t = key = row["pair_id"], row["source_language"], row["target_language"]
        if key not in discovery.expected or key in rows:
            raise ValueError(f"Unexpected or duplicate direction: {key}")
        pair = discovery.pairs[pid]
        if (row["run_id"], row["layer"], row["position"], row.get("component", "residual_post"),
                row.get("head")) != identity or (component != "residual_post" and
                (row["parent_run_id"] != parent or row["intervention_type"] != "replacement")):
            raise ValueError(f"Wrong intervention identity: {key}")
        if any(row[k] != v for k, v in pair.items()) or row["eligible"] is not discovery.eligibility[pid]:
            raise ValueError(f"Pair metadata or eligibility differs: {key}")
        patched = row["patched"]
        check_scores(patched, discovery.digits)
        desired, target = pair["desired_answer"], pair["target_answer"]
        base, denominator = discovery.target_scores[pid, t]
        logits = patched["digit_logits"]
        raw = None if desired == target else (logits[desired] - logits[target]) - (base[desired] - base[target])
        for field, expected in (("raw_effect", raw), ("denominator", denominator)):
            recorded = row[field]
            if (recorded is None) != (expected is None) or (
                    expected is not None and not math.isclose(recorded, expected, abs_tol=1e-9)):
                raise ValueError(f"Inconsistent {field}: {key}")
        rows[key] = patched
    if rows.keys() != discovery.expected:
        raise ValueError("Incomplete four-direction coverage")
    return rows


def contrasts(discovery, payload, identity):
    rows = validated_patches(discovery, payload, identity)
    parent = discovery.parent.name
    run_id, layer, position, component, head = identity
    result = []
    floor = discovery.config["denominator_floor"]
    for pid, pair in discovery.pairs.items():
        if pair["pair_type"] not in ANSWER_TYPES + CONTROL_TYPES:
            continue
        desired, target = pair["desired_answer"], pair["target_answer"]
        for t, s in (("en", "id"), ("id", "en")):
            base, denominator = discovery.target_scores[pid, t]
            within = effect(rows[pid, t, t], base, desired, target, discovery.digits, denominator, floor)
            cross = effect(rows[pid, s, t], base, desired, target, discovery.digits, denominator, floor)
            entry = dict(parent_run_id=parent, intervention_run_id=run_id, layer=layer, position=position,
                         component=component, head=head, **discovery.details[pid],
                         target_language=t, cross_source_language=s, denominator=denominator)
            for label, values in (("within", within), ("cross", cross)):
                entry.update({f"{label}_{k}": v for k, v in values.items()})
            entry.update({f"gap_{k}": cross[k] - within[k] if cross[k] is not None else None
                          for k in METRICS})
            result.append(entry)
    return result


class GroupResampling:
    """Reuse the same group draws for every layer, direction and component."""

    def __init__(self, groups, seed, replicates):
        self.groups = groups
        self.index = {g: i for i, g in enumerate(groups)}
        self.counts = np.random.default_rng(seed).multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=replicates)
        self.cache = {}
        self.interval_cache = {}

    def weights(self, rows):
        key = tuple((r["source_group"], r["target_group"]) for r in rows)
        if key not in self.cache:
            a, b = (np.array([self.index[g[i]] for g in key]) for i in (0, 1))
            weights = np.where(a == b, self.counts[:, a], self.counts[:, a] * self.counts[:, b])
            deletion = (np.arange(len(self.groups))[:, None] != a) & (np.arange(len(self.groups))[:, None] != b)
            self.cache[key] = weights, deletion
        return self.cache[key]

    def interval(self, rows, values):
        """Reuse the group weights, their totals and nonempty draws for every site."""
        result = dict(ci_low=None, ci_high=None, empty_replicates=None, delete_min=None, delete_max=None)
        if not len(values):
            return result
        key = tuple((r["source_group"], r["target_group"]) for r in rows)
        if key not in self.interval_cache:
            prepared = []
            for weights in self.weights(rows):
                totals = weights.sum(axis=1)
                keep = totals > 0
                empty = int((~keep).sum())
                prepared.append((weights[keep] if empty else weights,
                                 totals[keep] if empty else totals, empty))
            self.interval_cache[key] = prepared
        (weights, totals, empty), (deletion, remaining, _) = self.interval_cache[key]
        sampled = np.einsum("ij,j->i", weights, values) / totals
        deleted = np.einsum("ij,j->i", deletion, values) / remaining
        result["empty_replicates"] = empty
        if len(sampled):
            result["ci_low"], result["ci_high"] = np.quantile(sampled, [.025, .975]).tolist()
        if len(deleted):
            result["delete_min"], result["delete_max"] = float(deleted.min()), float(deleted.max())
        return result


def summarize(rows, resampling):
    groups = defaultdict(list)
    for r in rows:
        strata = ["all"]
        if r["position"] in ("a", "b") and r["pair_type"] == "operand_change":
            strata.append("changed_" + r["changed_operand"])
        for stratum in strata:
            for cohort in ("all", "eligible") if r["eligible"] else ("all",):
                groups[r["pair_type"], r["target_language"], stratum, cohort].append(r)
    summaries = []
    fields = ("parent_run_id", "intervention_run_id", "layer", "position", "component", "head")
    for (kind, lang, stratum, cohort), group in sorted(groups.items()):
        row = {k: group[0][k] for k in fields}
        row.update(pair_type=kind, target_language=lang, stratum=stratum, cohort=cohort, n=len(group),
                   source_groups=len({r["source_group"] for r in group}),
                   target_groups=len({r["target_group"] for r in group}))
        # Extract each column once. The three donor modes share each metric's validity mask.
        for metric, columns in SUMMARY_COLUMNS.items():
            valid = [r for r in group if r[columns[2]] is not None]
            row[f"{metric}_count"] = len(valid)
            if valid:
                values = np.asarray(list(map(itemgetter(*columns), valid)), dtype=float).T
                means = values.mean(axis=1).tolist()
            else:
                means = (None, None, None)
            for col, value in zip(columns, means):
                row["mean_" + col] = value
        stable = [r for r in group if r["gap_recovery"] is not None and r["denominator"] > 1]
        row["recovery_floor_1_count"] = len(stable)
        row["recovery_excluded"] = len(group) - row["recovery_count"] if kind in ANSWER_TYPES else 0
        for mode in ("within", "cross", "gap"):
            row[f"mean_{mode}_recovery_floor_1"] = float(np.mean([r[f"{mode}_recovery"] for r in stable])) if stable else None
        for metric in ("raw_effect", "recovery"):
            valid = [r for r in group if r[f"gap_{metric}"] is not None]
            values = np.array([r[f"gap_{metric}"] for r in valid])
            row.update({f"{metric}_{k}": v for k, v in resampling.interval(valid, values).items()})
        summaries.append(row)
    return summaries


def residual_jobs(discovery):
    for site, layer in product(discovery.config["sites"], range(discovery.config["layers"])):
        path = discovery.parent / f"{site}-{layer:02}.jsonl"
        yield path, (discovery.parent.name, layer, site, "residual_post", None)


def component_jobs(discovery, component_root, only_run=None):
    """Yield complete shards from each compatible component run, without pooling runs."""
    selection_path = component_root / "selection.json"
    if not selection_path.exists():
        return
    selection_bytes = selection_path.read_bytes()
    selection = json.loads(selection_bytes)
    if (selection["parent_run_id"] != discovery.parent.name
            or selection["baseline_sha256"] != discovery.baseline_hash):
        raise ValueError("Component selection has a different parent")
    configs = (sorted(component_root.glob("*/config.json")) if only_run is None else
               [component_root / only_run / "config.json"])
    for candidate in selection["selected"]:
        if (candidate["position"] not in discovery.config["sites"] or
                candidate["layer"] not in range(discovery.config["layers"])):
            raise ValueError("Invalid component selection site")
    for config_path in configs:
        run_id = config_path.parent.name
        config = json.loads(config_path.read_bytes())
        if (digest(json.dumps(config, sort_keys=True).encode())[:16] != run_id
                or config["parent_run_id"] != discovery.parent.name
                or config["selection_sha256"] != digest(selection_bytes)
                or config["denominator_floor"] != discovery.config["denominator_floor"]
                or any(config["runtime"][k] != discovery.config[k] for k in
                       ("model_id", "revision", "dtype", "attention_backend", "layers", "query_heads", "kv_heads"))):
            raise ValueError(f"Incompatible component run: {run_id}")
        jobs = [(r["position"], r["layer"], c, None) for r in selection["selected"]
                for c in ("attention_out", "mlp_out")]
        head_path = config_path.parent / "head_selection.json"
        if head_path.exists():
            heads = json.loads(head_path.read_bytes())
            if any(not any(all(r[k] == h[k] for k in ("position", "layer", "pair_type"))
                           for r in selection["selected"]) for h in heads):
                raise ValueError("Head site outside frozen branch selection")
            jobs.extend((h["position"], h["layer"], "query_head_out", i) for h in heads
                        for i in range(discovery.config["query_heads"]))
        for site, layer, comp, head in jobs:
            suffix = "" if head is None else f"-{head:02}"
            path = config_path.parent / f"{site}-{layer:02}-{comp}{suffix}.jsonl"
            yield path, (run_id, layer, site, comp, head)


def run(parent, output=None, component_root=None, replicates=1000, seed=42, smoke_only=False):
    started = perf_counter()
    if replicates < 1:
        raise ValueError("Replicates must be positive")
    discovery = Discovery(parent)
    component_root = component_root or parent.parents[1] / "components" / parent.name
    settings = dict(schema_version=2, json_decoder=JSON_DECODER, implementation_sha256=digest(Path(__file__).read_bytes()),
                    parent_run_id=parent.name, baseline_sha256=discovery.baseline_hash,
                    denominator_floor=discovery.config["denominator_floor"], sensitivity_floor=1,
                    seed=seed, replicates=replicates, numpy_version=np.__version__)
    analysis_id = digest(json.dumps(settings, sort_keys=True).encode())[:16]
    output = (output or parent.parents[1] / "answer_recovery" / parent.name) / analysis_id
    resampling = GroupResampling(discovery.groups, seed, replicates)
    selection_file = component_root / "selection.json"
    expected_hashes = {}
    if selection_file.exists():
        selection = json.loads(selection_file.read_bytes())
        if (selection["baseline_sha256"] != discovery.baseline_hash or
                selection["parent_run_id"] != parent.name):
            raise ValueError("Selection refers to another baseline")
        expected_hashes = selection["shards"]
    jobs = list(residual_jobs(discovery))
    if smoke_only:
        path, identity = jobs[0]
        data = path.read_bytes()
        if expected_hashes and expected_hashes.get(path.name) != digest(data):
            raise ValueError(f"Residual shard disagrees with selection: {path}")
        rows = contrasts(discovery, data, identity)
        summaries = summarize(rows, resampling)
        n = sum(r["eligible"] and r["pair_type"] == "operand_change" for r in rows)
        print(f"Smoke passed: {len(rows)} matched contrasts ({n} eligible operand-change), "
              f"{len(summaries)} summary rows, {perf_counter()-started:.2f}s")
        return
    jobs.extend(component_jobs(discovery, component_root))
    if len({identity for _, identity in jobs}) != len(jobs):
        raise ValueError("Duplicate intervention in the selection manifests")
    output.mkdir(parents=True, exist_ok=True)
    # A pending head selection and a completed empty selection have different provenance.
    metadata = sorted(component_root.glob("*/config.json")) + sorted(component_root.glob("*/head_selection.json"))
    if selection_file.exists():
        metadata.append(selection_file)
    metadata_hashes = {str(p.relative_to(component_root)): file_digest(p) for p in metadata}
    sources = {identity: file_digest(path) if path.exists() else None for path, identity in jobs}
    snapshot = digest(dump_record([analysis_id, list(sources.items()), metadata_hashes]))
    if verified_outputs(output, snapshot):
        print(f"Reused verified answer recovery for {sum(v is not None for v in sources.values())} shards "
              f"in {perf_counter()-started:.2f}s. Results: {output}")
        return output
    write_file(output / "config.json", json.dumps(settings, indent=2).encode(), freeze=True)
    write_file(output / "coverage.csv", csv_bytes(discovery.coverage))
    write_file(output / "coverage_summary.csv", csv_bytes(discovery.coverage_summary()))
    accuracy = []
    for lang in LANGS:
        prompts = [p for (pid, language), p in discovery.baseline.items() if language == lang]
        accuracy.append(dict(language=lang, prompts=len(prompts),
                             correct=sum(p["prediction"] == discovery.digits[p["question"]["answer"]]
                                         for p in prompts)))
    write_file(output / "baseline_accuracy.csv", csv_bytes(accuracy))
    all_summaries, inventory = [], []
    completed = reused = 0
    output_hashes = {}
    for path, identity in jobs:
        run_id, layer, position, comp, head = identity
        status = dict(intervention_run_id=run_id, layer=layer, position=position, component=comp,
                      head=head, source_file=str(path), status="missing", source_sha256="")
        inventory.append(status)
        source_hash = sources[identity]
        if source_hash is None:
            continue
        if comp == "residual_post" and expected_hashes and expected_hashes.get(path.name) != source_hash:
            raise ValueError(f"Residual shard disagrees with selection: {path}")
        status.update(status="complete", source_sha256=source_hash)
        folder = output / run_id
        folder.mkdir(exist_ok=True)
        table = folder / (path.stem + ".csv")
        cache = folder / (path.stem + ".summary.json")
        try:
            saved = load_record(cache.read_bytes())
        except (FileNotFoundError, ValueError):
            saved = {}
        if (isinstance(saved, dict) and saved.get("source_sha256") == source_hash and table.exists()
                and saved.get("contrast_sha256") == file_digest(table)
                and saved.get("summary_sha256") == digest(dump_record(saved.get("summary")))):
            summaries = saved["summary"]
            reused += 1
        else:
            data = path.read_bytes()
            if digest(data) != source_hash:
                raise ValueError(f"Shard changed during analysis: {path}")
            rows = contrasts(discovery, data, identity)
            summaries = summarize(rows, resampling)
            table_data = csv_bytes(rows)
            write_file(table, table_data)
            write_file(cache, dump_record(dict(source_sha256=source_hash, summary_sha256=digest(dump_record(summaries)),
                       contrast_sha256=digest(table_data), summary=summaries)))
            completed += 1
        for artifact in (table, cache):
            output_hashes[str(artifact.relative_to(output))] = file_digest(artifact)
        all_summaries.extend(summaries)
    write_file(output / "inventory.csv", csv_bytes(inventory))
    component_runs = []
    for config_path in sorted(component_root.glob("*/config.json")):
        run_id = config_path.parent.name
        branch = [r for r in inventory if r["intervention_run_id"] == run_id and r["head"] is None]
        heads = [r for r in inventory if r["intervention_run_id"] == run_id and r["head"] is not None]
        head_file = config_path.parent / "head_selection.json"
        component_runs.append(dict(run_id=run_id, branches_complete=sum(r["status"] == "complete" for r in branch),
                                   branches_expected=len(branch), head_selection_available=head_file.exists(),
                                   heads_complete=sum(r["status"] == "complete" for r in heads),
                                   heads_expected=len(heads)))
    write_file(output / "component_status.json", json.dumps(dict(selection_available=selection_file.exists(),
               runs=component_runs), indent=2).encode())
    write_file(output / "summary.csv", csv_bytes(all_summaries) if all_summaries else b"")
    for name in ("config.json", "coverage.csv", "coverage_summary.csv", "baseline_accuracy.csv",
                 "inventory.csv", "component_status.json", "summary.csv"):
        output_hashes[name] = file_digest(output / name)
    mark_verified(output, snapshot, output_hashes)
    print(f"{completed} analyzed, {reused} reused, {len(jobs)-completed-reused} missing shards. "
          f"{perf_counter()-started:.2f}s. Results: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--component-root", type=Path)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    run(args.parent, args.output, args.component_root, args.replicates, args.seed, args.smoke_only)
