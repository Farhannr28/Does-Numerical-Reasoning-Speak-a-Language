"""Experiment 2: component interchange at discovery-selected residual sites."""
import argparse
from collections import defaultdict
import csv
import io
import json
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from tqdm.auto import tqdm

from data.scripts.problems import write_file
from .component_selection import baseline_index, digest, eligible, select
from .model import load_model, load_tokenizer, runtime_metadata
from .residual import (LANGS, SITES, ResidualReplay, batches, check_batch_parity,
                       compact_batch, encode_question, final_logits, load_discovery)


@contextmanager
def branch_hook(block, component, cols, heads, head=None, donor=None):
    """Capture a branch before residual addition, or replace only its selected vector."""
    captures = []

    def edit(x):
        if captures:
            raise RuntimeError("Component hook fired twice")
        rows = torch.arange(len(cols), device=x.device)
        if component == "query_head_out":
            if not 0 <= head < heads or x.shape[-1] != block.self_attn.head_dim * heads:
                raise ValueError("Unexpected query-head projection layout")
            x_view = x.unflatten(-1, (heads, block.self_attn.head_dim))
            index = (rows, cols, head)
        else:
            x_view = x
            index = (rows, cols)
        captures.append(x_view[index].detach() if donor is None else None)
        if donor is None:
            return None
        changed = x_view.clone()
        changed[index] = donor
        return changed.reshape_as(x)

    def pre_hook(module, args):
        changed = edit(args[0])
        if changed is not None:
            return (changed, *args[1:])

    def post_hook(module, args, output):
        structured = isinstance(output, tuple)
        changed = edit(output[0] if structured else output)
        if changed is not None:
            return (changed, *output[1:]) if structured else changed

    if component == "query_head_out":
        handle = block.self_attn.o_proj.register_forward_pre_hook(pre_hook)
    else:
        module = {"attention_out": block.self_attn, "mlp_out": block.mlp}[component]
        handle = module.register_forward_hook(post_hook)
    try:
        yield captures
        if len(captures) != 1:
            raise RuntimeError("Component hook did not fire")
    finally:
        handle.remove()


class ComponentReplay(ResidualReplay):
    """clean holds the input to the selected block, shared across interventions."""

    @torch.inference_mode()
    def donors(self, site, component, head, size):
        vectors = []
        block = self.decoder.layers[self.index + 1]
        for start in range(0, len(self.clean), size):
            rows = slice(start, start + size)
            hidden = self.clean[rows]
            with branch_hook(block, component, self.cols[site][rows],
                             self.model.config.num_attention_heads, head) as captured:
                block(hidden, **self.block_args(hidden, rows))
            vectors.append(captured[0])
        return torch.cat(vectors)

    @torch.inference_mode()
    def intervene(self, src, tgt, vectors, site, component, head):
        block = self.decoder.layers[self.index + 1]
        hidden = self.clean[tgt]
        args = self.block_args(hidden, tgt)
        with branch_hook(block, component, self.cols[site][tgt], self.model.config.num_attention_heads,
                         head, vectors[src]):
            hidden = block(hidden, **args)
        for i in range(self.index + 2, len(self.decoder.layers)):
            hidden = self.decoder.layers[i](hidden, **args)
        return self.model.lm_head(self.decoder.norm(hidden[:, -1:]))[:, 0].float()


def smoke(replay, tokenizer, prompts, pair, site, component, head, vectors, parity, size=2):
    source = [prompts[pair["source_problem_id"], lang] for lang in LANGS]
    target = [prompts[pair["target_problem_id"], lang] for lang in reversed(LANGS)]
    others = list(prompts.values())[:max(0, size - len(source))]
    source = (source + others)[:size]
    target = (target + list(reversed(others)))[:size]
    model = replay.model
    block = replay.decoder.layers[replay.index + 1]

    def cols(batch):
        width = max(len(p.input_ids) for p in batch)
        return [width - len(p.input_ids) + p.positions[site][-1] for p in batch]

    def indices(batch):
        return [replay.keys[p.question.problem_id, p.question.language] for p in batch]

    with branch_hook(block, component, cols(source), model.config.num_attention_heads, head) as src:
        clean = final_logits(model, tokenizer, source)
    with branch_hook(block, component, cols(target), model.config.num_attention_heads, head, src[0]):
        expected = final_logits(model, tokenizer, target)
    for batch, reference in ((source, clean), (target, expected)):
        observed = replay.intervene(indices(source), indices(batch), vectors, site, component, head)
        torch.testing.assert_close(observed, reference, atol=parity["atol"], rtol=parity["rtol"])
        if not torch.equal(observed.argmax(-1), reference.argmax(-1)):
            raise ValueError("Replay and full-forward predictions differ")


def metrics(pair, after, baseline, lang, floor):
    target = pair["target_answer"]
    desired = pair["desired_answer"]
    source = pair["source_answer"]
    before = baseline[pair["target_problem_id"], lang]
    digits = before["digit_ids"]
    scores = after["digit_logits"]
    change = scores[desired] - before["digit_logits"][desired]
    effect = denominator = recovery = None
    if desired != target:
        margin = before["digit_logits"][desired] - before["digit_logits"][target]
        effect = scores[desired] - scores[target] - margin
        ref = baseline[pair["reference_problem_id"], lang]["digit_logits"]
        denominator = ref[desired] - ref[target] - margin
        if denominator > floor:
            recovery = effect / denominator
    prediction = after["prediction"]
    return dict(patched=after, desired_hit=prediction == digits[desired],
                source_copy=prediction == digits[source], target_retained=prediction == digits[target],
                numeric=prediction in digits, desired_logit_change=change, raw_effect=effect,
                desired_vs_source=scores[desired] - scores[source], denominator=denominator, recovery=recovery)


def distinct_patches(directions, replay, vectors):
    """Exactly equal donor bytes at the same target give the same intervention."""
    identities = {}
    donor_ids = []
    for row in vectors.detach().contiguous().view(torch.uint8).cpu().numpy():
        key = row.tobytes()
        donor_ids.append(identities.setdefault(key, len(identities)))
    representatives = {}
    expansion = []
    for p, s, t in directions:
        src = replay.keys[p["source_problem_id"], s]
        tgt = replay.keys[p["target_problem_id"], t]
        key = donor_ids[src], tgt
        if key not in representatives:
            representatives[key] = (len(representatives), src, tgt)
        expansion.append(representatives[key][0])
    return [(s, t) for _, s, t in representatives.values()], expansion


def aggregate(rows):
    groups = defaultdict(list)
    fields = ("layer", "position", "component", "head", "pair_type", "source_language", "target_language")
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    for key, group in groups.items():
        for cohort in ("all", "eligible"):
            observed = group if cohort == "all" else [r for r in group if r["eligible"]]
            result = dict(zip(fields, key), cohort=cohort, n=len(observed))
            for metric in ("raw_effect", "recovery", "desired_hit", "source_copy", "target_retained",
                           "numeric", "desired_logit_change", "desired_vs_source"):
                values = [r[metric] for r in observed if r[metric] is not None]
                result["mean_" + metric] = mean(values) if values else None
                if metric == "recovery":
                    result["recovery_count"] = len(values)
            yield result


def _run(parent, output, size, smoke_only):
    if size < 1:
        raise ValueError("Batch size must be positive")
    selection = select(parent, output)
    config, baseline = baseline_index(parent)
    model = load_model(config["seed"], force_fp32=config["dtype"] == "torch.float32")
    tokenizer = load_tokenizer()
    runtime = runtime_metadata(model, config["seed"])
    for key in ("dtype", "revision", "attention_backend", "model_id", "layers", "query_heads", "kv_heads"):
        if runtime[key] != config[key]:
            raise ValueError(f"Model differs from parent: {key}")
    unique, pairs = load_discovery()
    prompts = {k: encode_question(tokenizer, q) for k, q in unique.items()}
    parity = check_batch_parity(model, tokenizer, list(prompts.values()))
    for chunk in batches(list(prompts), size):
        batch = [prompts[k] for k in chunk]
        for p, k in zip(batch, chunk):
            if any(getattr(p, f) != baseline[k][f] for f in ("input_ids", "positions", "digit_ids")):
                raise ValueError(f"Tokenization differs from parent: {k}")
        scores = compact_batch(final_logits(model, tokenizer, batch), batch[0].digit_ids)
        for k, s in zip(chunk, scores):
            torch.testing.assert_close(torch.tensor(s["digit_logits"]), torch.tensor(baseline[k]["digit_logits"]),
                                       atol=parity["atol"], rtol=parity["rtol"])
            if s["prediction"] != baseline[k]["prediction"]:
                raise ValueError(f"Baseline prediction differs from parent: {k}")
    settings = dict(implementation_sha256=digest(Path(__file__).read_bytes()), schema_version=1, parent_run_id=parent.name, runtime=runtime, batch_size=size,
                    selection_sha256=digest((output / "selection.json").read_bytes()),
                    denominator_floor=config["denominator_floor"])
    run_id = digest(json.dumps(settings, sort_keys=True).encode())[:16]
    out = output / run_id
    out.mkdir(parents=True, exist_ok=True)
    write_file(out / "config.json", json.dumps(settings, indent=2).encode(), freeze=True)
    directions = list(product(pairs, LANGS, LANGS))
    eligibility = {p["pair_id"]: eligible(p, baseline) for p in pairs}
    digits = next(iter(prompts.values())).digit_ids
    selected = selection["selected"]
    print(f"{len(selected)*2*len(directions):,} branch interventions; "
          f"up to {2*config['query_heads']*len(directions):,} head interventions.", flush=True)
    aggregates, attention = [], []
    smoke_pair = next(p for p in pairs if p["pair_type"] == "operation_transfer")

    def stage(jobs):
        if not jobs:
            return
        replay = ComponentReplay(model, prompts)
        for candidate, component, head in tqdm(jobs, desc="Component sites"):
            layer, site = candidate["layer"], candidate["position"]
            suffix = "" if head is None else f"-{head:02}"
            path = out / f"{site}-{layer:02}-{component}{suffix}.jsonl"
            if smoke_only or not path.exists():
                while replay.index < layer - 1:
                    replay.advance(size)
                if model.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(model.device)
                vectors = replay.donors(site, component, head, size)
                smoke(replay, tokenizer, prompts, smoke_pair, site, component, head, vectors, parity, size)
                work, expansion = distinct_patches(directions, replay, vectors)
                first = work[:size]

                def patch_chunk(chunk):
                    src, tgt = map(list, zip(*chunk))
                    return compact_batch(replay.intervene(src, tgt, vectors, site, component, head),
                                         digits)

                patch_chunk(first)  # Warm up this batch shape.
                started = perf_counter()
                patch_chunk(first)
                rate = len(first) / (perf_counter() - started)
                print(f"{site} L{layer} {component}: {rate:.1f} examples/s; "
                      f"{len(work)} distinct patches, estimated {len(work)/rate:.0f}s; "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB allocated, "
                      f"{torch.cuda.max_memory_reserved()/2**30:.2f} GiB reserved", flush=True)
                if smoke_only:
                    continue
                rows = []
                started = perf_counter()
                predictions = [pred for chunk in batches(work, size) for pred in patch_chunk(chunk)]
                for (p, s, t), idx in zip(directions, expansion):
                    after = predictions[idx]
                    row = dict(**p, run_id=run_id, parent_run_id=parent.name, source_language=s,
                               target_language=t, layer=layer, position=site, component=component,
                               head=head, intervention_type="replacement", eligible=eligibility[p["pair_id"]],
                               **metrics(p, after, baseline, t, config["denominator_floor"]))
                    rows.append(json.dumps(row))
                performance = dict(logical_examples=len(rows), distinct_patches=len(work),
                                   batch_size=size, elapsed_seconds=perf_counter() - started,
                                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
                write_file(path.with_suffix(".timing.json"), json.dumps(performance).encode())
                write_file(path, ("\n".join(rows) + "\n").encode())
            results = list(map(json.loads, path.read_text().splitlines()))
            keys = {(r["pair_id"], r["source_language"], r["target_language"]) for r in results}
            identity = (run_id, layer, site, component, head)
            if keys != expected_keys or len(results) != len(directions) or any(
                (r["run_id"], r["layer"], r["position"], r["component"], r["head"]) != identity
                for r in results
            ):
                raise ValueError(f"Inconsistent shard: {path}")
            aggregates.extend(aggregate(results))
            if component == "attention_out":
                effects = [r["raw_effect"] for r in results if r["eligible"] and r["pair_type"] == candidate["pair_type"]]
                if effects and mean(effects) > 0:
                    attention.append(dict(candidate, attention_effect=mean(effects)))

    expected_keys = {(p["pair_id"], s, t) for p, s, t in directions}
    jobs = [(c, component, None) for c in sorted(selected, key=lambda x: x["layer"])
            for component in ("attention_out", "mlp_out")]
    if smoke_only:
        if jobs:
            stage(jobs[:2] + [(jobs[0][0], "query_head_out", 0)])
        return out
    stage(jobs)
    head_sites = []
    for kind in ("operand_change", "operation_transfer"):
        valid = [c for c in attention if c["pair_type"] == kind]
        if valid:
            head_sites.append(min(valid, key=lambda c: (-c["attention_effect"], c["layer"], SITES.index(c["position"]))))
    write_file(out / "head_selection.json", json.dumps(head_sites, indent=2).encode(), freeze=True)
    stage([(c, "query_head_out", h) for c in sorted(head_sites, key=lambda x: x["layer"])
           for h in range(config["query_heads"])])
    if aggregates:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
        write_file(out / "summary.csv", buf.getvalue().encode())
    return out


def run_components(parent, output, size=16, smoke_only=False):
    """Retry an OOM using a smaller, separately identified batch configuration."""
    while True:
        try:
            return _run(parent, output, size, smoke_only)
        except torch.OutOfMemoryError:
            if size <= 1:
                raise
            size = max(1, size // 2)
            print(f"CUDA OOM. Retrying with batch size {size} in its own run directory.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-only", action="store_true")
    mode.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    output = args.parent.parents[1] / "components" / args.parent.name
    if args.select_only:
        print(select(args.parent, output)["selected"])
    else:
        print(run_components(args.parent, output, args.batch_size, args.smoke_only))
