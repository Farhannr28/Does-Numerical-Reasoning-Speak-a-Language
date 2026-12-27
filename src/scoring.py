"""Full-vocabulary next-token scoring and a separate short generation diagnostic."""
import re

import torch

from .tokenization import EncodedQuestion


def padded_inputs(tokenizer, batch, device, side):
    return tokenizer.pad({"input_ids": [p.input_ids for p in batch]}, padding=True,
                         padding_side=side, return_attention_mask=True,
                         return_tensors="pt").to(device)


@torch.inference_mode()
def final_logits(model, tokenizer, batch: list[EncodedQuestion], padding_side="left"):
    inputs = padded_inputs(tokenizer, batch, model.device, padding_side)
    mask = inputs.attention_mask
    position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
    if padding_side == "left":
        # Every row ends on its prediction token; project the full vocabulary only there.
        return model(**inputs, position_ids=position_ids, use_cache=False,
                     logits_to_keep=1).logits[:, 0].float()
    columns = torch.arange(mask.size(1), device=model.device)
    final = columns.expand_as(mask).masked_fill(mask == 0, -1).max(dim=1).values
    # Right-padded rows may end in different columns. Project only the union
    # of those columns while keeping the entire vocabulary for every row.
    keep, inverse = torch.unique(final, sorted=True, return_inverse=True)
    logits = model(**inputs, position_ids=position_ids, use_cache=False, logits_to_keep=keep).logits
    return logits[torch.arange(len(batch), device=model.device), inverse].float()


@torch.inference_mode()
def score_batch(model, tokenizer, batch: list[EncodedQuestion], padding_side="left"):
    last = final_logits(model, tokenizer, batch, padding_side)
    predictions = last.argmax(-1).tolist()
    digit_ids = torch.tensor([p.digit_ids for p in batch], device=model.device)
    digit_logits = last.gather(1, digit_ids).tolist()
    return [dict(predicted_token_id=pred, first_token_correct=pred == p.digit_ids[p.question.answer],
                 digit_logits=scores) for p, pred, scores in zip(batch, predictions, digit_logits)]


@torch.inference_mode()
def generate_diagnostics(model, tokenizer, batch: list[EncodedQuestion], max_new_tokens=5):
    inputs = padded_inputs(tokenizer, batch, model.device, "left")
    output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.pad_token_id)
    continuations = output[:, inputs.input_ids.size(1):].tolist()
    results = []
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    for prompt, ids in zip(batch, continuations):
        stop = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
        text = tokenizer.decode(ids[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        match = re.search(r"[0-9]+", text)
        answer = str(prompt.question.answer)
        results.append(dict(response=text, generated_ids=ids[:stop + 1], reached_eos=stop < len(ids),
                            numeric_first=ids[0] in prompt.digit_ids,
                            exact_correct=text == answer, parsed_correct=bool(match and match[0] == answer)))
    return results
