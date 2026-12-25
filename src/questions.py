"""Read the saved bilingual pair prompts in file order, retaining each role and language."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    language: str
    template_id: str
    text: str
    answer: int
    problem_id: str | None
    character_spans: dict[str, list[int]] | None
    row_index: int
    prompt_id: str
    pair_id: str
    role: str


def load_questions(path: Path, split: str) -> list[Question]:
    questions = []
    labels = {}
    with path.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError(f"Unexpected split for {row['pair_id']}")
            for role in ("source", "target"):
                answer = row[f"{role}_answer"]
                if len(str(answer)) != 1 or str(answer) not in "0123456789":
                    raise ValueError(f"Invalid digit answer: {answer!r}")
                for language, suffix in (("en", "english"), ("id", "indo")):
                    column = f"{role}_{suffix}"
                    question = Question(language, row["template_id"], row[column], int(answer),
                                        row.get(f"{role}_problem_id"),
                                        row.get("character_spans", {}).get(column),
                                        index, row["prompt_id"], row["pair_id"], role)
                    key = language, question.template_id, question.text
                    label = question.answer, question.problem_id, question.character_spans
                    if key in labels and labels[key] != label:
                        raise ValueError(f"Conflicting labels or metadata for {key}")
                    labels[key] = label
                    questions.append(question)
    if not questions:
        raise ValueError(f"Empty prompt file: {path}")
    return questions
