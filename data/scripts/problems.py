import json
import random
import pandas as pd
from collections import defaultdict

# Distance Buckets
def get_distance_bucket(dist):
    if dist == 1:
        return '1'
    elif dist in [2, 3]:
        return '2-3'
    elif dist in [4, 5]:
        return '4-5'
    elif dist in [6, 7, 8]:
        return '6-8'
    return None

records_by_strata = defaultdict(list)

# Generate all possible single-digit pairs
for op in ['max', 'min']:
    for a in range(10):
        for b in range(10):
            if a == b: continue # Equal numbers are skipped
            
            dist = abs(a - b)
            bucket = get_distance_bucket(dist)
            if not bucket: continue
            
            ans = max(a, b) if op == 'max' else min(a, b)
            correct_idx = 0 if ans == a else 1
            
            record = {
                "problem_id": f"cmp_{op}_{a:02d}_{b:02d}",
                "task": "comparison",
                "operation": op,
                "operands": [a, b],
                "answer": ans,
                "metadata": {
                    "operand_digits": [1, 1],
                    "answer_digits": 1,
                    "numerical_distance": dist,
                    "distance_bucket": bucket,
                    "correct_operand_index": correct_idx,
                    "operand_order": "ascending" if a < b else "descending"
                }
            }
            
            # Stratify by (bucket, operation, left/right)
            strata_key = (bucket, op, correct_idx)
            records_by_strata[strata_key].append(record)

# Balancing the Dataset
min_strata_size = min(len(group) for group in records_by_strata.values())
print(f"Balancing to {min_strata_size} examples per (distance_bucket, operation, correct_index) group.")

balanced_dataset = []
for group in records_by_strata.values():
    random.shuffle(group)
    balanced_dataset.extend(group[:min_strata_size])

random.shuffle(balanced_dataset)

# Save to JSONL
output_file = '../raw/problems.jsonl'
with open(output_file, 'w') as f:
    for record in balanced_dataset:
        # Remove the temporary distance_bucket from metadata
        del record['metadata']['distance_bucket']
        f.write(json.dumps(record) + '\n')

print(f"Saved {len(balanced_dataset)} records to {output_file}")

# Show sample and balance statistics
df = pd.DataFrame(balanced_dataset)
metadata_df = pd.json_normalize(df['metadata'])
df = pd.concat([df.drop(columns=['metadata']), metadata_df], axis=1)

print("\n--- Balance Statistics ---")
print(pd.crosstab([df['operation'], df['correct_operand_index']], df['numerical_distance'].apply(get_distance_bucket)))