import json
import argparse
from pathlib import Path
from collections import defaultdict

from problems import write_file

parser = argparse.ArgumentParser()

parser.add_argument("-o", "--output_folder", type=str, required=True, help="Output folder name inside ../prompts/")
parser.add_argument("-v", "--version", type=int, required=True, default=1, help="Prompt template version to use (canonical = 1)")

data_dir = Path(__file__).resolve().parents[1]
parser.add_argument("--raw-dir", type=Path, default=data_dir / "raw")
parser.add_argument("--prompts-dir", type=Path, default=data_dir / "prompts")
args = parser.parse_args()

# Load the template
templates = {}
with open(args.raw_dir / 'templates.json', 'r') as f:
    data = json.load(f)
    for k, v in data.items():
        if v["version"] == args.version:
            templates[v["operation"]] = v["templates"]

# Load the original problems to lookup operands easily
problems_map = {}
with open(args.raw_dir / 'problems.jsonl', 'r') as f:
    for line in f:
        p = json.loads(line)
        problems_map[p['problem_id']] = p

prompts_by_split = defaultdict(list)
prompt_counter = 1

# Load the pairs
with open(args.raw_dir / 'pairs.jsonl', 'r') as f:
    for line in f:
        pair = json.loads(line)

        source_prob = problems_map[pair['source_problem_id']]
        target_prob = problems_map[pair['target_problem_id']]

        src_op = source_prob['operation']
        src_a, src_b = source_prob['operands']

        tgt_op = target_prob['operation']
        tgt_a, tgt_b = target_prob['operands']

        prompt_record = {
            "prompt_id": f"{pair['split']}_{pair['pair_type']}_{prompt_counter:03d}",
            "split": pair['split'],
            "pair_id": pair['pair_id'],
            "template_id": f"V{args.version}",
            "source_english": templates[src_op]['en'].format(a=src_a, b=src_b),
            "source_indo": templates[src_op]['id'].format(a=src_a, b=src_b),
            "target_english": templates[tgt_op]['en'].format(a=tgt_a, b=tgt_b),
            "target_indo": templates[tgt_op]['id'].format(a=tgt_a, b=tgt_b),
            "source_answer": source_prob['answer'],
            "target_answer": target_prob['answer'],
            "desired_answer": pair['desired_answer']
        }
        prompts_by_split[pair['split']].append(prompt_record)
        prompt_counter += 1

# Ensure output directory exists
output_dir = args.prompts_dir / args.output_folder
output_dir.mkdir(parents=True, exist_ok=True)

# Save to JSONL for each split
for split, split_prompts in prompts_by_split.items():
    output_file = output_dir / f"{split}.jsonl"
    write_file(output_file, "".join(json.dumps(p) + "\n" for p in split_prompts).encode())
    print(f"Saved {len(split_prompts)} {split} prompts to {output_file}")
