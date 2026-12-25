"""Encode the exact user text from JSONL and align its saved character spans."""
from dataclasses import dataclass

from .questions import Question


@dataclass
class EncodedQuestion:
    question: Question
    rendered_text: str
    input_ids: list[int]
    digit_ids: list[int]
    positions: dict[str, list[int]]


def continuation_ids(tokenizer, rendered, prompt_ids, continuation):
    ids = tokenizer.encode(rendered + continuation, add_special_tokens=False)
    if ids[:len(prompt_ids)] != prompt_ids:
        return None
    return ids[len(prompt_ids):]


def digit_token_ids(tokenizer, rendered: str, prompt_ids: list[int]) -> list[int]:
    digits = []
    for digit in range(10):
        ids = continuation_ids(tokenizer, rendered, prompt_ids, str(digit))
        if ids is None or len(ids) != 1 or tokenizer.decode(ids) != str(digit):
            raise ValueError(f"Digit {digit} is not a single continuation at the chat boundary")
        digits.append(ids[0])
    if len(set(digits)) != 10:
        raise ValueError("Digit token IDs must be distinct")
    return digits


def encode_question(tokenizer, question: Question) -> EncodedQuestion:
    messages = [{"role": "user", "content": question.text}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    native = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=False)
    if ids != native:
        raise ValueError("Rendered prompt and native chat template token IDs differ")

    positions = {"final": [len(ids) - 1]}
    if question.character_spans is not None:
        # Locate the user turn independently of any repeated content in the system turn.
        marker = "__USER_TEXT__"
        skeleton = tokenizer.apply_chat_template([{"role": "user", "content": marker}],
                                                 tokenize=False, add_generation_prompt=True)
        prefix, suffix = skeleton.split(marker)
        if rendered != prefix + question.text + suffix:
            raise ValueError("Could not align user content in the rendered chat")
        for name, (start, end) in question.character_spans.items():
            if not 0 <= start < end <= len(question.text):
                raise ValueError(f"Invalid span for {name}")
            indices = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                       if a < len(prefix) + end and b > len(prefix) + start]
            decoded = tokenizer.decode([ids[i] for i in indices]).strip()
            if decoded != question.text[start:end]:
                raise ValueError(f"Token alignment for {name} decoded to {decoded!r}")
            positions[name] = indices
        positions["operation_last"] = positions["operation"][-1:]
    return EncodedQuestion(question, rendered, ids, digit_token_ids(tokenizer, rendered, ids),
                           positions)
