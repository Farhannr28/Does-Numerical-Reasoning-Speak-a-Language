"""Checkpoint the held-out inference stages used by the Experiment 5 notebook."""
from collections import defaultdict
from dataclasses import asdict
from tempfile import TemporaryDirectory
from pathlib import Path
import json

import torch
from tqdm.auto import tqdm

from data.scripts.problems import write_file
from .answer_recovery import digest, file_digest
from .components import ComponentReplay
from .model import runtime_metadata
from .questions import Question
from .residual import batches, compact_batch
from .scoring import final_logits, generate_diagnostics
from .tokenization import encode_question
from .validation import DESIGN, FAMILIES, ROOT, preflight, rows
from .validation_replay import capture_heads, score_head_jobs


def dump(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False).encode()


def encoded_families(tokenizer, folder):
    encoded = defaultdict(dict)
    for i, row in enumerate(rows(folder / "prompts.jsonl")):
        family, pid, lang = (row[k] for k in ("family", "problem_id", "language"))
        q = Question(lang, family, row["text"], row["answer"], pid, row["character_spans"], i,
                     f"{family}/{pid}/{lang}", "", "clean")
        encoded[family][pid, lang] = encode_question(tokenizer, q)
    if len({tuple(p.digit_ids) for family in encoded.values() for p in family.values()}) != 1:
        raise ValueError("Answer IDs differ across held-out prompts")
    return encoded


def checkpoint(path, compute):
    marker = path.with_suffix(".sha256")
    if path.exists() and marker.exists() and file_digest(path) == marker.read_text():
        return json.loads(path.read_bytes())
    value = compute()
    payload = dump(value)
    write_file(path, payload)
    write_file(marker, digest(payload).encode())
    return value


def clean_scores(model, tokenizer, prompts, size):
    result = []
    for batch in batches(list(prompts.values()), size):
        scores = compact_batch(final_logits(model, tokenizer, batch), batch[0].digit_ids)
        diagnostics = generate_diagnostics(model, tokenizer, batch, max_new_tokens=5)
        for prompt, score, diagnostic in zip(batch, scores, diagnostics, strict=True):
            result.append(dict(**asdict(prompt), **score, **diagnostic))
    return result


@torch.inference_mode()
def evaluate_family(model, tokenizer, prompts, jobs, size, folder, *, reuse_copy_logits=False):
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            baseline = checkpoint(folder / "baseline.json", lambda: clean_scores(model, tokenizer, prompts, size))
            break
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            print(f"Clean baseline OOM; retrying at batch {size}", flush=True)
    clean = {(r["question"]["problem_id"], r["question"]["language"]): r for r in baseline}
    digits = baseline[0]["digit_ids"]
    groups = defaultdict(list)
    for j in jobs:
        groups[j["layer"], j["position"], j["component"], tuple(j["heads"])].append(j)
    replay = ComponentReplay(model, prompts)
    vectors = None
    previous = None
    for (layer, site, comp, heads), group in tqdm(sorted(groups.items(), key=lambda item: (
            item[0][0], item[0][2] == "residual_post", item[0])), desc="Validation shards"):
        tag = "-".join(map(str, heads)) or "all"
        path = folder / f"{layer:02}-{site}-{comp}-{tag}.json"
        def compute():
            nonlocal vectors, previous
            src = [(j["source"], j["source_language"]) for j in group]
            tgt = [(j["target"], j["target_language"]) for j in group]
            method = "replacement"
            unchanged = [None] * len(group)
            if reuse_copy_logits and group[0]["intervention"] == "copy_control":
                method = "clean_donor_readout"
                values = [{k: clean[key][k] for k in ("prediction", "digit_logits")} for key in src]
                unique = 0
            else:
                depth = layer if comp == "residual_post" else layer - 1
                while replay.index < depth:
                    replay.advance(size)
                if replay.index != depth:
                    raise ValueError("Invalid replay order")
                pairs = list(zip(src, tgt))
                if comp == "query_head_out":
                    if previous != (layer, site):
                        vectors = capture_heads(replay, site, size)
                        previous = layer, site
                    indices = [(replay.keys[s], replay.keys[t]) for s, t in pairs]
                    source_indices, target_indices = map(list, zip(*indices))
                    selected = vectors[:, list(heads)]
                    unchanged = (selected[source_indices] == selected[target_indices]).flatten(1).all(1).tolist()
                    values, unique = score_head_jobs(replay, indices, vectors, site, list(heads), digits, size)
                else:
                    donors = None if comp == "residual_post" else replay.donors(site, comp, None, size)
                    work = list(dict.fromkeys(pairs))
                    unique = len(work)
                    scores = {}
                    for batch in batches(work, size):
                        s, t = map(list, zip(*batch))
                        logits = replay.patch(s, t, site) if donors is None else replay.intervene(
                            [replay.keys[k] for k in s], [replay.keys[k] for k in t], donors, site, comp, None)
                        scores.update(zip(batch, compact_batch(logits, digits), strict=True))
                    values = [scores[k] for k in pairs]
            return dict(method=method, unique_jobs=unique, batch_size=size, rows=[dict(**j, patched=v, unchanged_vector=u)
                        for j, v, u in zip(group, values, unchanged, strict=True)])
        while True:
            if replay is None:
                replay = ComponentReplay(model, prompts)
            try:
                saved = checkpoint(path, compute)
                break
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                # advance() updates its clean block states chunk by chunk. Rebuild
                # from embeddings after an interrupted advance before retrying.
                replay = vectors = previous = None
                print(f"OOM on {path.name}; retrying at batch {size}", flush=True)
        if len(saved["rows"]) != len(group):
            raise ValueError(f"Incomplete shard {path}")
        if any({k: r[k] for k in j} != j for r, j in zip(saved["rows"], group, strict=True)):
            raise ValueError(f"Job identities differ in {path}")


def run(model, tokenizer, smoke, size, output):
    # Preflight uses hard links for immutable files. Drive supports ordinary
    # atomic replacements but may reject hard links; stage those files locally.
    folder = output / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        local = Path(temporary)
        prepared = preflight(local)
        for path in local.iterdir():
            write_file(folder/path.name, path.read_bytes())
    design = json.loads(DESIGN.read_text())
    runtime = runtime_metadata(model, design["seed"])
    if (runtime["model_id"], runtime["revision"], runtime["dtype"], runtime["attention_backend"]) != (
            design["model"], design["revision"], "torch.float32", "eager"):
        raise ValueError("Validation runtime differs from the design")
    tolerances = None
    if smoke is not None:
        from .validation_replay import VALIDATION_FP32_ATOL

        expected = {(f, s["layer"], s["position"], size) for f in FAMILIES for s in design["sites"]}
        observed = {(r["family"], r["layer"], r["position"], r["batch_size"]) for r in smoke}
        if observed != expected:
            raise ValueError("Incomplete discovery smoke report for the selected batch size")
        tolerances = dict(atol=VALIDATION_FP32_ATOL, rtol=1e-4)
        if any(any(r["parity"][k] != v for k, v in tolerances.items()) for r in smoke):
            raise ValueError("Smoke report has different FP32 parity tolerances")
    encoded = encoded_families(tokenizer, folder)
    freeze = dict(runtime=runtime, preflight=prepared, batch_size=size, design=design,
                  discovery_smoke="skipped" if smoke is None else "passed",
                  parity=tolerances,
                  prompt_hash=digest(dump([asdict(p) for family in encoded.values() for p in family.values()])),
                  code={str(p.relative_to(ROOT)):file_digest(p) for p in sorted((ROOT/"src").glob("*.py"))},
                  protocol=file_digest(ROOT/"experiments/5_heldout_validation.md"))
    out = output / digest(dump(freeze))[:16]
    out.mkdir(parents=True, exist_ok=True)
    frozen = out/"frozen.json"
    if frozen.exists() and frozen.read_bytes() != dump(freeze):
        raise ValueError("Frozen validation settings differ")
    write_file(frozen, dump(freeze))
    if smoke is not None:
        write_file(out/"discovery_smoke.json", dump(smoke))
    jobs = list(rows(folder/"jobs.jsonl"))
    for family, prompts in encoded.items():
        evaluate_family(model, tokenizer, prompts, [j for j in jobs if j["family"] == family], size, out/family,
                        reuse_copy_logits=smoke is not None)
    return out
