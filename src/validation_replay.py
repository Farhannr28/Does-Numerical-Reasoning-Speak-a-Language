"""Experiment 5 discovery smoke test for batched singleton and joint head replacements."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
from time import perf_counter

import torch

from data.scripts.problems import write_file
from .components import ComponentReplay, branch_hook, smoke
from .model import load_model, load_tokenizer, runtime_metadata
from .pilot import check_batch_parity
from .questions import Question
from .residual import batches, compact_batch, hooked_logits
from .scoring import final_logits
from .tokenization import encode_question
from .validation import DESIGN, ROOT, FAMILIES, LANGS, render_prompt, rows


VALIDATION_FP32_ATOL = 2e-4


@torch.inference_mode()
def capture_heads(replay, site, batch_size):
    """Capture all query-head outputs at one semantic position before o_proj."""
    layer = replay.decoder.layers[replay.index + 1]
    heads = replay.model.config.num_attention_heads
    vectors = []
    for start in range(0, len(replay.clean), batch_size):
        batch = slice(start, start + batch_size)
        hidden = replay.clean[batch]
        cols = replay.cols[site][batch]
        def capture(module, args):
            x = args[0].unflatten(-1, (heads, layer.self_attn.head_dim))
            vectors.append(x[torch.arange(len(cols), device=x.device), cols].detach())

        before = len(vectors)
        handle = layer.self_attn.o_proj.register_forward_pre_hook(capture)
        try:
            layer(hidden, **replay.block_args(hidden, batch))
        finally:
            handle.remove()
        if len(vectors) != before + 1:
            raise RuntimeError("Expected one o_proj input per clean batch")
    return torch.cat(vectors)


@torch.inference_mode()
def replay_heads(replay, targets, site, heads, donor):
    """Edit the selected query heads together on each target and replay subsequent blocks."""
    block = replay.decoder.layers[replay.index + 1]
    count = replay.model.config.num_attention_heads
    if not heads or len(set(heads)) != len(heads) or min(heads) < 0 or max(heads) >= count:
        raise ValueError("Invalid query-head set")
    hidden = replay.clean[targets]
    cols = replay.cols[site][targets]
    if donor.shape != (len(targets), len(heads), block.self_attn.head_dim):
        raise ValueError("Unexpected donor shape")
    calls = 0

    def replace(module, args):
        nonlocal calls
        calls += 1
        x = args[0].clone().unflatten(-1, (count, block.self_attn.head_dim))
        batch = torch.arange(len(cols), device=x.device)
        x[batch[:, None], cols[:, None], heads] = donor
        return (x.flatten(-2), *args[1:])

    args = replay.block_args(hidden, targets)
    handle = block.self_attn.o_proj.register_forward_pre_hook(replace)
    try:
        hidden = block(hidden, **args)
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError("Expected one joint query-head edit")
    for layer in replay.decoder.layers[replay.index + 2:]:
        hidden = layer(hidden, **args)
    return replay.model.lm_head(replay.decoder.norm(hidden[:, -1:]))[:, 0].float()


def score_head_jobs(replay, jobs, vectors, site, heads, digits, batch_size):
    """Share exact (donor bytes, target) jobs within a fixed family, site and head set."""
    selected = vectors[:, heads]
    byte_rows = selected.contiguous().view(torch.uint8).cpu().numpy()
    donor_ids = [v.tobytes() for v in byte_rows]
    index = {}
    work = []
    expansion = []
    for source, target in jobs:
        key = (donor_ids[source], target)
        if key not in index:
            index[key] = len(work)
            work.append((source, target))
        expansion.append(index[key])
    scores = []
    for chunk in batches(work, batch_size):
        sources, targets = map(list, zip(*chunk))
        scores.extend(compact_batch(replay_heads(replay, targets, site, heads, selected[sources]), digits))
    return [scores[i] for i in expansion], len(work)


def direct_heads(model, tokenizer, batch, site, heads, donor=None):
    """Independent full-forward reference using the existing single-head hooks."""
    position, layer = site
    width = max(len(p.input_ids) for p in batch)
    cols = [width - len(p.input_ids) + p.positions[position][-1] for p in batch]
    with ExitStack() as stack:
        captures = [stack.enter_context(branch_hook(model.model.layers[layer], "query_head_out", cols,
                    model.config.num_attention_heads, h, None if donor is None else donor[:, j]))
                    for j, h in enumerate(heads)]
        logits = final_logits(model, tokenizer, batch)
    return logits, torch.stack([c[0] for c in captures], dim=1) if donor is None else None


@torch.inference_mode()
def discovery_smoke(model, tokenizer, design, batch_size):
    if batch_size < 2:
        raise ValueError("Use a batch size of at least two for bilingual parity")
    problems = {p["problem_id"]: p for p in rows(ROOT / "data/raw/problems.jsonl") if p["split"] == "discovery"}
    pairs = [p for p in rows(ROOT / "data/raw/pairs.jsonl") if p["split"] == "discovery"]
    templates = json.loads((ROOT / "data/raw/templates.json").read_text())
    report = []
    for family in FAMILIES:
        for site in design["sites"]:
            started = perf_counter()
            pair = next(p for p in pairs if p["pair_type"] == site["task"])
            sample_ids = list(dict.fromkeys([pair["source_problem_id"], pair["target_problem_id"], *problems]))
            prompts = {}
            for pid in sample_ids[:batch_size]:
                for lang in LANGS:
                    r = render_prompt(templates, family, problems[pid], lang)
                    q = Question(lang, family, r["text"], r["answer"], pid, r["character_spans"],
                                 len(prompts), f"{family}/{pid}/{lang}", "", "clean")
                    prompts[pid, lang] = encode_question(tokenizer, q)
            parity = check_batch_parity(model, tokenizer, list(prompts.values()), fp32_atol=VALIDATION_FP32_ATOL)
            keys = list(prompts)[:batch_size]
            targets = keys[2:] + keys[:2]
            # Alternate donor language while preserving distinct source/target problems.
            targets = [targets[j ^ 1] if (j ^ 1) < len(targets) else targets[j] for j in range(len(targets))]
            if len(keys) == 2:
                targets = [(pair["target_problem_id"], lang) for lang in reversed(LANGS)]
            src, tgt = ([prompts[k] for k in ks] for ks in (keys, targets))
            digits = src[0].digit_ids
            if any(p.digit_ids != digits for p in prompts.values()):
                raise ValueError("Inconsistent context-specific digit IDs")
            position, layer = site["position"], site["layer"]
            replay = ComponentReplay(model, prompts)
            for _ in range(layer):
                replay.advance(batch_size)
            vectors = capture_heads(replay, position, batch_size)
            sources, destinations = ([replay.keys[k] for k in ks] for ks in (keys, targets))
            checks = 0

            def compare(actual, expected):
                torch.testing.assert_close(actual, expected, atol=parity["atol"], rtol=parity["rtol"])
                if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
                    raise ValueError("Full-vocabulary prediction changed during replay")

            for group in [[h] for h in site["heads"]] + [site["heads"]]:
                clean, donor = direct_heads(model, tokenizer, src, (position, layer), group)
                expected, _ = direct_heads(model, tokenizer, tgt, (position, layer), group, donor)
                compare(replay_heads(replay, sources, position, group, vectors[sources][:, group]), clean)
                compare(replay_heads(replay, destinations, position, group, vectors[sources][:, group]), expected)
                jobs = list(zip(sources, destinations))
                scores, unique = score_head_jobs(replay, jobs + jobs, vectors, position, group, digits, batch_size)
                for row, reference in zip(scores, compact_batch(expected, digits) * 2, strict=True):
                    torch.testing.assert_close(torch.tensor(row["digit_logits"]), torch.tensor(reference["digit_logits"]),
                                               atol=parity["atol"], rtol=parity["rtol"])
                    if row["prediction"] != reference["prediction"]:
                        raise ValueError("Deduplicated prediction differs")
                if unique > len(jobs):
                    raise ValueError("Duplicate head jobs escaped deduplication")
                checks += 1
            # Benchmark the nominated joint set after its correctness and warm-up runs.
            cuda = model.device.type == "cuda"
            if cuda:
                torch.cuda.synchronize(model.device)
                torch.cuda.reset_peak_memory_stats(model.device)
            measured = perf_counter()
            _, physical = score_head_jobs(replay, jobs + jobs, vectors, position, site["heads"],
                                          digits, batch_size)
            if cuda:
                torch.cuda.synchronize(model.device)
            elapsed = perf_counter() - measured
            benchmark = dict(logical_jobs=2 * len(jobs), physical_jobs=physical,
                             seconds=elapsed, physical_jobs_per_second=physical / elapsed,
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device) if cuda else None,
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(model.device) if cuda else None)
            for component in ("attention_out", "mlp_out"):
                donors = replay.donors(position, component, None, batch_size)
                smoke(replay, tokenizer, prompts, pair, position, component, None, donors, parity)
            replay.advance(batch_size)
            block = model.model.layers[layer]
            _, donor = hooked_logits(model, tokenizer, src, block, position)
            expected, _ = hooked_logits(model, tokenizer, tgt, block, position, donor)
            compare(replay.patch(keys, targets, position), expected)
            clean, donor = hooked_logits(model, tokenizer, src, model.model.layers[-1], "final")
            copied, _ = hooked_logits(model, tokenizer, tgt, model.model.layers[-1], "final", donor)
            compare(copied, clean)
            report.append(dict(family=family, layer=layer, position=position, head_sets_checked=checks,
                               batch_size=batch_size, seconds=perf_counter()-started, parity=parity,
                               joint_head_benchmark=benchmark))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--report", type=Path, help="Write the successful smoke report as JSON")
    args = parser.parse_args()
    design = json.loads(DESIGN.read_text())
    model = load_model(design["seed"], force_fp32=True)
    runtime = runtime_metadata(model, design["seed"])
    if (runtime["model_id"], runtime["revision"]) != (design["model"], design["revision"]):
        raise ValueError("Model differs from validation design")
    report = dict(runtime=runtime, design_sha256=sha256(DESIGN.read_bytes()).hexdigest(),
                  implementation_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  discovery_smoke=discovery_smoke(model, load_tokenizer(), design, args.batch_size))
    payload = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_file(args.report, (payload + "\n").encode())
    print(payload)
