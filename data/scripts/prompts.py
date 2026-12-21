import json
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("-o", "--output_file", type=str, required=True, help="Output file name to ../raw/prompts_[NAME].json")
parser.add_argument("-v", "--version", type=int, required=True, default=1, help="Prompt template version to use (canonical = 1)")

args = parser.parse_args()

# Load the template
templates = {}
with open('../raw/templates.json', 'r') as f:
    data = json.load(f)
    for k, v in data.items():
        if v["version"] == args.version:
            templates[v["operation"]] = v["templates"]

# Load the original problems to lookup operands easily
problems_map = {}
with open('../raw/problems.jsonl', 'r') as f:
    for line in f:
        p = json.loads(line)
        problems_map[p['problem_id']] = p

prompts = []
prompt_counter = 1

# Load the pairs
with open('../raw/pairs.jsonl', 'r') as f:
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
            "task": "comparison",
            "pair_id": pair['pair_id'],
            "template_id": "V1",
            "source_english": templates[src_op]['en'].format(a=src_a, b=src_b),
            "source_indo": templates[src_op]['id'].format(a=src_a, b=src_b),
            "target_english": templates[tgt_op]['en'].format(a=tgt_a, b=tgt_b),
            "target_indo": templates[tgt_op]['id'].format(a=tgt_a, b=tgt_b),
            "source_answer_text": str(source_prob['answer']),
            "target_answer_text": str(target_prob['answer']),
            "desired_answer_text": str(pair['desired_answer'])
        }
        prompts.append(prompt_record)
        prompt_counter += 1

# Save to JSONL
output_file = f"../raw/prompts_{args.output_file}.jsonl"
with open(output_file, 'w') as f:
    for p in prompts:
        f.write(json.dumps(p) + '\n')

print(f"Saved {len(prompts)} prompts to {output_file}")