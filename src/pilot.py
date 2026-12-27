"""Score every occurrence in a canonical prompt split."""
import argparse
import csv
import hashlib
import io
import json
import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from tqdm.auto import tqdm

from data.scripts.problems import write_file
from src.questions import load_questions
from src.model import load_model, load_tokenizer, runtime_metadata
from src.scoring import final_logits, generate_diagnostics, score_batch
from src.tokenization import encode_question

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "data/prompts/canonical"
PILOT = CANONICAL / "pilot.jsonl"
MANIFEST = ROOT / "data/raw/split_manifest.json"
METRICS = ("first_token_correct", "numeric_first", "exact_correct", "parsed_correct")


def check_batch_parity(model, tokenizer, prompts, *, fp32_atol=1e-4):
    sample = [min(prompts, key=lambda p: len(p.input_ids)),
              max(prompts, key=lambda p: len(p.input_ids))]
    single = torch.cat([final_logits(model, tokenizer, [p]) for p in sample])
    atol, rtol = (0.25, 0.02) if model.dtype == torch.bfloat16 else (fp32_atol, 1e-4)
    errors = {}
    for side in ("left", "right"):
        batched = final_logits(model, tokenizer, sample, side)
        try:
            torch.testing.assert_close(batched, single, atol=atol, rtol=rtol)
        except AssertionError as exc:
            digit_error = (batched[:, sample[0].digit_ids] - single[:, sample[0].digit_ids]).abs()
            raise AssertionError(
                f"Batch parity failed with {side} padding, dtype={model.dtype}, "
                f"lengths={[len(p.input_ids) for p in sample]}, "
                f"singleton predictions={single.argmax(-1).tolist()}, "
                f"batch predictions={batched.argmax(-1).tolist()}, "
                f"max digit-logit difference={digit_error.max().item():.6g}. "
                f"See the full-vocabulary comparison below.\n{exc}"
            ) from exc
        if not torch.equal(batched.argmax(-1), single.argmax(-1)):
            raise ValueError(f"Full-vocabulary prediction changed with {side} padding")
        errors[side] = (batched - single).abs().max().item()
    return dict(atol=atol, rtol=rtol, max_absolute_error=errors)


def evaluate_questions(model, tokenizer, questions, batch_size=8):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    prompts = [encode_question(tokenizer, q) for q in questions]
    digits = prompts[0].digit_ids
    if any(p.digit_ids != digits for p in prompts):
        raise ValueError("Inconsistent digit token IDs")
    parity = check_batch_parity(model, tokenizer, prompts)
    rows = []
    retries = []
    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats(model.device)
        torch.cuda.synchronize(model.device)
    start = perf_counter()
    with tqdm(total=len(prompts), desc="Baseline inference", unit="prompt") as progress:
        while len(rows) < len(prompts):
            batch = prompts[len(rows):len(rows) + batch_size]
            try:
                scores = score_batch(model, tokenizer, batch)
                diagnostics = generate_diagnostics(model, tokenizer, batch)
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                batch_size = len(batch) // 2
                retries.append(dict(offset=len(rows), attempted=len(batch), retry=batch_size))
                print(f"Reducing batch size to {batch_size} at occurrence {len(rows)}")
                continue
            for p, score, diag in zip(batch, scores, diagnostics, strict=True):
                rows.append(dict(**asdict(p.question), rendered_text=p.rendered_text, input_ids=p.input_ids,
                                 positions=p.positions, answer_token_ids=[digits[p.question.answer]],
                                 **score, **diag))
            progress.update(len(batch))
    if gpu:
        torch.cuda.synchronize(model.device)
    elapsed = perf_counter() - start
    summary = {}
    for language in ("en", "id"):
        group = [row for row in rows if row["language"] == language]
        summary[language] = dict(questions=len(group), **{
            metric: sum(row[metric] for row in group) / len(group) for metric in METRICS})
    return dict(questions=rows, summary=summary, parity=parity, digit_token_ids=digits,
                elapsed_seconds=elapsed, questions_per_second=len(rows) / elapsed, oom_retries=retries,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device) if gpu else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(model.device) if gpu else None)


def save_results(path, output_dir, evaluation, config):
    payload = path.read_bytes()
    pairs = [json.loads(line) for line in payload.splitlines()]
    occurrences = evaluation["questions"]
    if len(occurrences) != 4 * len(pairs):
        raise ValueError("Expected four scored occurrences for every input row")
    correct = {}
    for q in occurrences:
        row = pairs[q["row_index"]]
        suffix = {"en": "english", "id": "indo"}[q["language"]]
        column = f"{q['role']}_{suffix}"
        if (row["prompt_id"], row["pair_id"], row[column]) != (q["prompt_id"], q["pair_id"], q["text"]):
            raise ValueError("Result does not match the input occurrence")
        if column + "_raw_resp" in row:
            raise ValueError("Duplicate result for the same input occurrence")
        row[column + "_raw_resp"] = q["response"]
        match = re.search(r"[0-9]+", q["response"])
        row[column + "_pred"] = match[0] if match else None
        correct[column] = correct.get(column, 0) + q["parsed_correct"]

    config = dict(config, split=path.stem, evaluation_unit="row_role_language",
                  dataset_sha256=hashlib.sha256(payload).hexdigest(),
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    result = dict(run_id=run_id, config=config, pair_rows=len(pairs), **evaluation)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"baseline_summary_{run_id}.json"
    compact = {key: value for key, value in result.items() if key != "questions"}
    write_file(result_path, (json.dumps(compact, indent=2) + "\n").encode())
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
    write_file(output_dir / "eval_results.csv", csv_text.getvalue().encode())
    accuracy = {k: n / len(pairs) for k, n in correct.items()}
    write_file(output_dir / "baseline_accuracy.json", (json.dumps(accuracy, indent=2) + "\n").encode())
    return result_path, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", choices=("pilot", "discovery", "heldout", "all"), default="pilot")
    args = parser.parse_args()
    seed = json.loads(MANIFEST.read_bytes())["seed"]
    tokenizer = load_tokenizer()
    model = load_model(seed)
    config = dict(**runtime_metadata(model, seed), initial_batch_size=args.batch_size,
                  protocol="saved_canonical_v1", max_new_tokens=5)
    splits = ("pilot", "discovery", "heldout") if args.split == "all" else (args.split,)
    for split in splits:
        path = CANONICAL / f"{split}.jsonl"
        evaluation = evaluate_questions(model, tokenizer, load_questions(path, split), args.batch_size)
        saved, _ = save_results(path, ROOT / "results" / split, evaluation, config)
        print(saved, evaluation["summary"])
