import json
import random
import pandas as pd
from collections import defaultdict

MAX_TYPE_COUNT = 40

problems = []
with open('../raw/problems.jsonl', 'r') as f:
    for line in f:
        problems.append(json.loads(line))

random.shuffle(problems)

"""
Splitting the problems into:
    10% pilot 
    45% discovery
    45% heldout
"""
n = len(problems)
pilot_end = int(n * 0.10)
disc_end = pilot_end + int(n * 0.45)

split_assignments = {}
for i, p in enumerate(problems):
    if i < pilot_end:
        split = 'pilot'
    elif i < disc_end:
        split = 'discovery'
    else:
        split = 'heldout'
    split_assignments[p['problem_id']] = split

# Avoiding Leakage
problems_by_split = defaultdict(list)
for p in problems:
    problems_by_split[split_assignments[p['problem_id']]].append(p)

# Pair generation
def generate_pairs_for_split(split_name, split_problems):
    pairs = []
    pair_counter = 1
    
    # Pre-index problems for faster lookups\
    for i, p1 in enumerate(split_problems):
        for j, p2 in enumerate(split_problems):
            if i == j: continue
            
            op1, op2 = p1['operation'], p2['operation']
            ops1, ops2 = p1['operands'], p2['operands']
            ans1, ans2 = p1['answer'], p2['answer']
            
            same_op = (op1 == op2)
            same_op1 = (ops1[0] == ops2[0])
            same_op2 = (ops1[1] == ops2[1])
            same_ans = (ans1 == ans2)
            
            pair_type = None
            changed_fields = []
            
            # Determine Pair Type
            if same_op and (same_op1 ^ same_op2):
                pair_type = "operand_change"
                changed_fields.append("operand_2" if same_op1 else "operand_1")
            
            elif not same_op and same_op1 and same_op2:
                pair_type = "operator_change"
                changed_fields.append("operation")
                
            elif not same_op and not same_op1 and not same_op2 and not same_ans:
                pair_type = "operator_transfer"
                changed_fields.extend(["operation", "operand_1", "operand_2"])
                
            elif same_op and ops1[0] == ops2[1] and ops1[1] == ops2[0]:
                pair_type = "operand-order_control"
                changed_fields.extend(["operand_1", "operand_2"])
                
            elif not same_op1 and not same_op2 and same_ans:
                pair_type = "same_answer_control"
                changed_fields.extend(["operand_1", "operand_2"])
                if not same_op: changed_fields.append("operation")
            
            if pair_type:
                # Calculate desired answer based on pair type
                if pair_type == "operator_transfer":
                    desired_ans = max(ops2[0], ops2[1]) if op1 == 'max' else min(ops2[0], ops2[1])
                else:
                    desired_ans = ans1

                # Generate pair record                    
                pair_record = {
                    "pair_id": f"pair_cmp_{split_name[:3]}_{pair_counter:03d}",
                    "split": split_name,
                    "task": "comparison",
                    "pair_type": pair_type,
                    "source_problem_id": p1['problem_id'],
                    "target_problem_id": p2['problem_id'],
                    "source_answer": ans1,
                    "target_answer": ans2,
                    "desired_answer": desired_ans,
                    "changed_fields": changed_fields,
                    "metadata": {
                        "same_operation": same_op,
                        "same_operand_1": same_op1,
                        "same_operand_2": same_op2,
                        "same_answer": same_ans
                    }
                }
                pairs.append(pair_record)
                pair_counter += 1
                
    return pairs

# Generate pairs for all splits
all_pairs = []
for split_name, split_problems in problems_by_split.items():
    print(f"Generating pairs for {split_name} split (using {len(split_problems)} source problems)...")
    split_pairs = generate_pairs_for_split(split_name, split_problems)
    
    # Group pairs by type to balance
    pairs_by_type = defaultdict(list)
    for pair in split_pairs:
        pairs_by_type[pair['pair_type']].append(pair)
        
    print(f"  Found {len(pairs_by_type)} pair types.")
    
    if pairs_by_type:
        # Balance to the maximum representation of any present type defined as MAX_TYPE_COUNT
        for p_type, pairs in pairs_by_type.items():
            random.shuffle(pairs)
            all_pairs.extend(pairs[:MAX_TYPE_COUNT])

random.shuffle(all_pairs)

# Save to JSONL
pair_output_file = '../raw/pairs.jsonl'
with open(pair_output_file, 'w') as f:
    for pair in all_pairs:
        f.write(json.dumps(pair) + '\n')

print(f"\nSaved {len(all_pairs)} pairs to {pair_output_file}")

# Show distribution of pair types
df_pairs = pd.DataFrame(all_pairs)
print("\n--- Pair Type Distribution by Split ---")
print(pd.crosstab(df_pairs['split'], df_pairs['pair_type']))