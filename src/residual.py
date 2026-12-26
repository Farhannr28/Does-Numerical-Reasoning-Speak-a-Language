"""Experiment 1: post-block residual replacement on canonical discovery pairs."""
import argparse
import csv
import io
import hashlib
import json
from dataclasses import asdict
from itertools import product
from time import perf_counter

import torch
from tqdm.auto import tqdm
from transformers.masking_utils import create_causal_mask

from data.scripts.problems import write_file
from .model import load_model, load_tokenizer, runtime_metadata
from .pilot import CANONICAL, MANIFEST, ROOT, check_batch_parity
from .questions import load_questions
from .scoring import final_logits
from .tokenization import encode_question

SITES = ("final", "a", "b", "operation_last")
LANGS = ("en", "id")


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def hooked_logits(model, tokenizer, batch, layer, site, replacements=None):
    """Capture or replace one unpadded semantic position per left-padded row."""
    captured = []

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        rows = torch.arange(len(batch), device=hidden.device)
        cols = [hidden.size(1) - len(p.input_ids) + p.positions[site][-1] for p in batch]
        captured.append(hidden[rows, cols].detach().cpu().clone())
        if replacements is None:
            return
        changed = hidden.clone()
        changed[rows, cols] = replacements.to(hidden)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = layer.register_forward_hook(hook)
    try:
        logits = final_logits(model, tokenizer, batch)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one decoder block invocation")
    return logits, captured[0]


def load_discovery():
    path = CANONICAL / "discovery.jsonl"
    unique = {}
    for question in load_questions(path, "discovery"):
        key = question.problem_id, question.language
        previous = unique.setdefault(key, question)
        if previous.text != question.text or previous.answer != question.answer:
            raise ValueError(f"Inconsistent canonical question {key}")
    metadata = {r["pair_id"]: r for r in map(json.loads, (ROOT / "data/raw/pairs.jsonl").read_text().splitlines())
                if r["split"] == "discovery"}
    pairs = []
    for r in map(json.loads, path.read_text().splitlines()):
        pair = metadata[r["pair_id"]]
        for field in ("source_problem_id", "target_problem_id", "source_answer", "target_answer", "desired_answer"):
            if pair[field] != r[field]:
                raise ValueError(f"Inconsistent {field} for {r['pair_id']}")
        pairs.append(dict(pair, prompt_id=r["prompt_id"]))
    return unique, pairs


def compact_batch(logits, digits):
    predictions = logits.argmax(dim=-1).tolist()
    scores = logits[:, digits].tolist()
    return [dict(prediction=prediction, digit_logits=row)
            for prediction, row in zip(predictions, scores)]


class ResidualReplay:
    """Keep one layer of clean discovery states on device and replay downstream blocks."""

    @torch.inference_mode()
    def __init__(self, model, prompts):
        self.model = model
        self.decoder = model.model
        if any(kind != "full_attention" for kind in model.config.layer_types):
            raise ValueError("Residual replay requires full-attention Qwen2 blocks")
        self.keys = {key: i for i, key in enumerate(prompts)}
        width = max(len(p.input_ids) for p in prompts.values())
        ids = torch.zeros((len(prompts), width), dtype=torch.long, device=model.device)
        self.mask = torch.zeros_like(ids)
        cols = {site: [] for site in SITES}
        for i, prompt in enumerate(prompts.values()):
            offset = width - len(prompt.input_ids)
            ids[i, offset:] = torch.tensor(prompt.input_ids, device=model.device)
            self.mask[i, offset:] = 1
            for site in SITES:
                cols[site].append(offset + prompt.positions[site][-1])
        self.cols = {site: torch.tensor(values, device=model.device) for site, values in cols.items()}
        self.positions = (self.mask.cumsum(-1) - 1).clamp_min(0)
        self.clean = self.decoder.embed_tokens(ids)
        self.index = -1

    def block_args(self, hidden, rows):
        positions = self.positions[rows]
        mask = create_causal_mask(config=self.model.config, inputs_embeds=hidden,
                                  attention_mask=self.mask[rows], position_ids=positions,
                                  past_key_values=None)
        return dict(attention_mask=mask, position_ids=positions, use_cache=False,
                    position_embeddings=self.decoder.rotary_emb(hidden, positions))

    @torch.inference_mode()
    def advance(self, size):
        self.index += 1
        layer = self.decoder.layers[self.index]
        for start in range(0, len(self.clean), size):
            rows = slice(start, start + size)
            hidden = self.clean[rows]
            self.clean[rows] = layer(hidden, **self.block_args(hidden, rows))

    @torch.inference_mode()
    def patch(self, sources, targets, site):
        src = [self.keys[key] for key in sources]
        tgt = [self.keys[key] for key in targets]
        hidden = self.clean[tgt]  # Advanced indexing gives the patch a private copy.
        hidden[torch.arange(len(tgt), device=hidden.device), self.cols[site][tgt]] = (
            self.clean[src, self.cols[site][src]])
        if self.index + 1 < len(self.decoder.layers):
            args = self.block_args(hidden, tgt)
            for i in range(self.index + 1, len(self.decoder.layers)):
                hidden = self.decoder.layers[i](hidden, **args)
        return self.model.lm_head(self.decoder.norm(hidden[:, -1:]))[:, 0].float()


def check_replay(model, tokenizer, prompts, pair, size, parity):
    sources = [(pair["source_problem_id"], lang) for lang in LANGS]
    targets = [(pair["target_problem_id"], lang) for lang in reversed(LANGS)]
    # Exercise the active batch shape as well as the particular bilingual pair.
    extra = [key for key in prompts if key not in sources + targets][:max(0, size - 2)]
    sources.extend(extra)
    targets.extend(reversed(extra))
    sources, targets = sources[:size], targets[:size]
    # Include a longest prompt so the check exercises the sweep's padding width.
    keys = sources + targets + [max(prompts, key=lambda k: len(prompts[k].input_ids))]
    replay = ResidualReplay(model, {key: prompts[key] for key in keys})
    layers = model.model.layers
    for index, layer in enumerate(layers):
        replay.advance(size)
        if index not in (0, len(layers) // 2, len(layers) - 1):
            continue
        for site in SITES:
            _, vectors = hooked_logits(model, tokenizer, [prompts[k] for k in sources], layer, site)
            expected, _ = hooked_logits(model, tokenizer, [prompts[k] for k in targets], layer, site, vectors)
            observed = replay.patch(sources, targets, site)
            torch.testing.assert_close(observed, expected, atol=parity["atol"], rtol=parity["rtol"])
            if not torch.equal(observed.argmax(-1), expected.argmax(-1)):
                raise ValueError(f"Replay prediction changed at block {index}, position {site}")


def run(model, tokenizer, size, smoke_only, config):
    unique, pairs = load_discovery()
    prompts = {k: encode_question(tokenizer, q) for k, q in unique.items()}
    keys = list(prompts)
    digits = prompts[keys[0]].digit_ids
    if any(p.digit_ids != digits for p in prompts.values()):
        raise ValueError("Inconsistent digit token IDs")
    directions = [(p, s, t) for p in pairs for s, t in product(LANGS, repeat=2)]
    layers = model.model.layers
    print(f"{len(pairs)} pairs, {len(keys)} unique prompts, "
          f"{len(directions)*len(layers)*len(SITES)} planned patched examples", flush=True)
    parity = check_batch_parity(model, tokenizer, list(prompts.values()))
    pair = pairs[0]
    source = [prompts[pair["source_problem_id"], lang] for lang in LANGS]
    target = [prompts[pair["target_problem_id"], lang] for lang in reversed(LANGS)]
    expected = final_logits(model, tokenizer, source)
    identity, vector = hooked_logits(model, tokenizer, source, layers[-1], "final")
    self_patch, _ = hooked_logits(model, tokenizer, source, layers[-1], "final", vector)
    started = perf_counter()
    positive, _ = hooked_logits(model, tokenizer, target, layers[-1], "final", vector)
    for observed in (identity, self_patch, positive):
        torch.testing.assert_close(observed, expected, atol=parity["atol"], rtol=parity["rtol"])
    print(f"Residual smoke passed. Two patched prompts in {perf_counter()-started:.3f}s. "
          f"Padding parity {parity}", flush=True)
    if smoke_only:
        return
    config = dict(config, sites=SITES, denominator_floor=0.001, batch_size=size)
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "results/discovery/residual" / run_id
    out.mkdir(parents=True, exist_ok=True)
    baseline = {}
    for chunk in batches(keys, size):
        scores = final_logits(model, tokenizer, [prompts[k] for k in chunk])
        baseline.update(zip(chunk, compact_batch(scores, digits)))
    write_file(out / "baseline.json", json.dumps(dict(config=config, parity=parity, prompts=[
        dict(**asdict(prompts[k]), **baseline[k]) for k in keys])).encode())
    summary = []
    for site in SITES:
        for index, layer in enumerate(tqdm(layers, desc=f"Residual patching · {site}", unit="layer")):
            path = out / f"{site}-{index:02}.jsonl"
            if path.exists():
                summarize(path, summary)
                continue
            cache = {}
            for chunk in batches(keys, size):
                _, vectors = hooked_logits(model, tokenizer, [prompts[k] for k in chunk], layer, site)
                cache.update(zip(chunk, vectors))
            rows = []
            for chunk in batches(directions, size):
                sources = [(p["source_problem_id"], s) for p, s, t in chunk]
                targets = [(p["target_problem_id"], t) for p, s, t in chunk]
                patched, _ = hooked_logits(model, tokenizer, [prompts[k] for k in targets], layer,
                                           site, torch.stack([cache[k] for k in sources]))
                for (p, s, t), key, after in zip(chunk, targets, compact_batch(patched, digits)):
                    base = baseline[key]
                    desired, original = p["desired_answer"], p["target_answer"]
                    ref = p["reference_problem_id"]
                    change = after["digit_logits"][desired] - base["digit_logits"][desired]
                    effect = denominator = recovery = None
                    if desired != original:
                        effect = change - (after["digit_logits"][original] - base["digit_logits"][original])
                        ref_scores = baseline[ref, t]["digit_logits"]
                        denominator = (ref_scores[desired] - ref_scores[original]
                                       - base["digit_logits"][desired] + base["digit_logits"][original])
                        if denominator > config["denominator_floor"]:
                            recovery = effect / denominator
                    eligible = all(baseline[k, lang]["prediction"] == digits[unique[k, lang].answer]
                                   for k in (p["source_problem_id"], key[0], ref) if k for lang in LANGS)
                    rows.append(json.dumps(dict(**p, run_id=run_id, layer=index, position=site,
                                                source_language=s, target_language=t, eligible=eligible,
                                                patched=after, desired_hit=after["prediction"] == digits[desired],
                                                target_retained=after["prediction"] == digits[original],
                                                source_copy=after["prediction"] == digits[p["source_answer"]],
                                                desired_logit_change=change, raw_effect=effect,
                                                denominator=denominator, recovery=recovery)))
            write_file(path, ("\n".join(rows) + "\n").encode())
            summarize(path, summary)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
    write_file(out / "summary.csv", stream.getvalue().encode())
    return out


def summarize(path, summary):
    groups = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            key = (row["layer"], row["position"], row["pair_type"],
                   row["source_language"], row["target_language"])
            group = groups.setdefault(key, [])
            group.append(row)
    for key, rows in groups.items():
        fields = ("layer", "position", "pair_type", "source_language", "target_language")
        values = dict(zip(fields, key))
        values.update(n=len(rows), eligible=sum(r["eligible"] for r in rows))
        for metric in ("raw_effect", "recovery", "desired_logit_change", "desired_hit", "target_retained"):
            observed = [r[metric] for r in rows if r[metric] is not None]
            values["mean_" + metric] = sum(observed) / len(observed) if observed else None
            if metric == "recovery":
                values["recovery_count"] = len(observed)
        summary.append(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    seed = json.loads(MANIFEST.read_bytes())["seed"]
    model = load_model(seed)
    config = runtime_metadata(model, seed)
    for path in (CANONICAL / "discovery.jsonl", MANIFEST, ROOT / "data/raw/pairs.jsonl"):
        config[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    run(model, load_tokenizer(), args.batch_size, args.smoke_only, config)
