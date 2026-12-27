"""Experiment 4. Measure operation transfer on the canonical discovery pairs."""
import argparse
import csv
import json
import os
from tempfile import NamedTemporaryFile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from data.scripts.problems import write_file
from .answer_recovery import (Discovery, GroupResampling, JSON_DECODER, component_jobs,
                              csv_bytes, digest, file_digest, mark_verified, residual_jobs,
                              validated_patches, verified_outputs)
from .head_localization import patch_rows, summarize_head, summarize_reversals

TASK = "operation_transfer"
TABLES = ("directions", "contrasts", "reversals")
HEAD_TABLES = ("head_directions", "head_contrasts", "target_reversal_contrasts")


def check_design(discovery):
    for prompt in discovery.baseline.values():
        pos = prompt["positions"]
        if (pos["operation_last"] != pos["operation"][-1:]
                or not 0 <= min(pos["operation"]) <= max(pos["operation"]) < min(pos["a"] + pos["b"])
                or pos["final"] != [len(prompt["input_ids"]) - 1]):
            raise ValueError("Invalid pre-operand alignment")
    bundles = defaultdict(list)
    for pair in discovery.pairs.values():
        if pair["pair_type"] == TASK:
            target = discovery.problems[pair["target_problem_id"]]
            bundles[pair["source_problem_id"], target["group_id"], target["operation"]].append(
                tuple(target["operands"]))
    if not bundles or any(len(v) != 2 or v[0] != v[1][::-1] for v in bundles.values()):
        raise ValueError("Missing target reversal")


def analyze_site(discovery, payload, identity, resampling, directory, snapshot):
    patches = validated_patches(discovery, payload, identity)
    rows = [r for r in patch_rows(discovery, patches, identity) if r["pair_type"] != "operand_change"]
    directions, contrasts = summarize_head(rows, TASK, resampling)
    reversals = summarize_reversals(rows, TASK, resampling)
    files = {}
    for name, records in zip(("pairs", *TABLES), (rows, directions, contrasts, reversals)):
        for r in records:
            r["component"] = identity[3]
        data = csv_bytes(records)
        write_file(directory / f"{name}.csv", data)
        files[f"{name}.csv"] = digest(data)
    mark_verified(directory, snapshot, files)


def run(parent, component, localization, *, smoke_only=False, output=None):
    started = perf_counter()
    d = Discovery(parent)
    check_design(d)
    if not verified_outputs(localization, localization.name):
        raise ValueError(f"Invalid Experiment 2B outputs in {localization}")
    manifest_path = localization / "candidate_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest["parent_run_id"] != parent.name or manifest["component_run_id"] != component.name
            or manifest["baseline_sha256"] != d.baseline_hash or not manifest["complete"]
            or manifest["analysis_id"] != localization.name):
        raise ValueError("Head analysis differs from the discovery run")
    seed, replicates = manifest["seed"], manifest["replicates"]
    settings = dict(parent=parent.name, component=component.name, head_manifest=file_digest(manifest_path),
                    baseline=d.baseline_hash, seed=seed, replicates=replicates, numpy=np.__version__,
                    decoder=JSON_DECODER, code={name: file_digest(Path(__file__).with_name(name))
                    for name in ("operation_transfer.py", "answer_recovery.py", "head_localization.py")})
    analysis = digest(json.dumps(settings, sort_keys=True).encode())[:16]
    out = (output or parent.parents[1] / TASK / parent.name) / analysis
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((component.parent / "selection.json").read_bytes())
    jobs = list(residual_jobs(d)) + list(component_jobs(d, component.parent, component.name))
    if smoke_only:
        jobs = [(p, i) for p, i in jobs if p.stem in
                ("operation_last-02", "final-35", "operation_last-02-attention_out",
                 "operation_last-02-query_head_out-12")]
    hashes = manifest["input_sha256"]
    for name in ("config.json", "head_selection.json", "../selection.json"):
        if file_digest(component / name) != hashes[name]:
            raise ValueError(f"Changed component input {name}")
    inventory = []
    resampling = GroupResampling(d.groups, seed, replicates)
    computed = 0
    for path, identity in jobs:
        run_id, layer, position, branch, head = identity
        payload = path.read_bytes()
        checksum = digest(payload)
        expected = selection["shards"] if run_id == parent.name else hashes
        if checksum != expected[path.name]:
            raise ValueError(f"Changed intervention shard {path}")
        if head is None:
            directory = out / run_id / path.stem
            directory.mkdir(parents=True, exist_ok=True)
            snapshot = digest((analysis + checksum).encode())
            if not verified_outputs(directory, snapshot):
                analyze_site(d, payload, identity, resampling, directory, snapshot)
                computed += 1
            pairs = directory / "pairs.csv"
        else:
            directory = localization
            pairs = directory / "pair_effects.csv"
        inventory.append(dict(run_id=run_id, layer=layer, position=position, component=branch,
                              head=head, sha256=checksum, pair_table=os.path.relpath(pairs, out)))
    print(f"{len(jobs)} sites checked, {computed} sites scored in {perf_counter()-started:.2f}s")
    if smoke_only:
        return out
    if verified_outputs(out, analysis):
        return out
    for table, source in zip(TABLES, HEAD_TABLES):
        with NamedTemporaryFile(dir=out, mode="w", newline="", delete=False) as stream:
            writer = None
            for path, identity in jobs:
                if identity[-1] is not None:
                    continue
                with (out / identity[0] / path.stem / f"{table}.csv").open() as part:
                    reader = csv.DictReader(part)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
            with (localization / f"{source}.csv").open() as part:
                for row in csv.DictReader(part):
                    if row["pair_type"] != "operand_change":
                        row.update(component="query_head_out", localization_task=TASK)
                        writer.writerow(row)
        Path(stream.name).replace(out / f"{table}.csv")
    write_file(out / "coverage.csv", csv_bytes(d.coverage))
    write_file(out / "coverage_summary.csv", csv_bytes(d.coverage_summary()))
    write_file(out / "inventory.csv", csv_bytes(inventory))
    write_file(out / "config.json", json.dumps(settings, indent=2).encode())
    files = [f"{name}.csv" for name in (*TABLES, "coverage", "coverage_summary", "inventory")]
    mark_verified(out, analysis, {name: file_digest(out / name) for name in [*files, "config.json"]})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "component", "localization"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    print(run(**vars(parser.parse_args())))
