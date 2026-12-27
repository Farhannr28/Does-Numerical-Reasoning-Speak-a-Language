"""Compute Experiment 5 endpoints from completed held-out prediction shards."""
import json
from collections import defaultdict
from statistics import mean
import numpy as np

from data.scripts.problems import write_file
from .answer_recovery import GroupResampling, csv_bytes, effect, file_digest
from .head_localization import summarize_head, summarize_reversals
from .validation import ROOT, FAMILIES, LANGS, rows


def analyze(out):
    problems = {r["problem_id"]:r for r in rows(ROOT/"data/raw/problems.jsonl") if r["split"] == "heldout"}
    pairs = {r["pair_id"]:r for r in rows(ROOT/"data/raw/pairs.jsonl") if r["split"] == "heldout"}
    frozen = json.loads((out/"frozen.json").read_bytes())
    design = frozen["design"]
    weights = GroupResampling(sorted({r["group_id"] for r in problems.values()}), design["seed"], 1000)
    tables = defaultdict(list)
    ablated = defaultdict(dict)
    wording = defaultdict(dict)
    for family in FAMILIES:
        folder = out/family
        clean = {}
        for path in [folder/"baseline.json", *sorted(folder.glob("[0-9]*.json"))]:
            if file_digest(path) != path.with_suffix(".sha256").read_text():
                raise ValueError(f"Changed shard {path}")
            data = json.loads(path.read_bytes())
            if path.name == "baseline.json":
                for r in data:
                    q = r["question"]
                    correct = r["prediction"] == r["digit_ids"][q["answer"]]
                    clean[q["problem_id"], q["language"]] = r, correct
                    p = problems[q["problem_id"]]
                    tables["baseline"].append(dict(family=family, language=q["language"], problem=q["problem_id"],
                        operation=p["operation"], correct_position=p["operands"].index(q["answer"]), correct=correct,
                        **{k:r[k] for k in ("response","numeric_first","exact_correct","parsed_correct")}))
                continue
            patch = []
            for j in data["rows"]:
                s, t = problems[j["source"]], problems[j["target"]]
                lang = j["target_language"]
                b, correct = clean[t["problem_id"], lang]
                after = j["patched"]
                digits = b["digit_ids"]
                group = dict(source_group=s["group_id"], target_group=t["group_id"])
                meta = dict(family=family, layer=j["layer"], position=j["position"], component=j["component"],
                            head=",".join(map(str,j["heads"])), parent_run_id=design["revision"], intervention_run_id=out.name)
                if j["intervention"] == "resample":
                    answer = t["answer"]
                    alt = next(i for i in t["operands"] if i != answer)
                    loss = (b["digit_logits"][answer]-b["digit_logits"][alt]
                            -after["digit_logits"][answer]+after["digit_logits"][alt])
                    row = dict(**meta, **group, language=lang, source=j["source"], target=j["target"],
                               unchanged_vector=j.get("unchanged_vector"), donor_correct=clean[j["source"],lang][1],
                               accuracy_loss_pp=100*(int(correct)-int(after["prediction"]==digits[answer])), margin_loss=loss)
                    tables["ablation"].append(row)
                    ablated[family,j["position"],lang,j["target"]][tuple(j["heads"])] = row
                    continue
                pair = pairs[j["pair_id"]]
                a, z = pair["desired_answer"], t["answer"]
                ref = pair["reference_problem_id"]
                den = None
                if a != z:
                    v = clean[ref,lang][0]["digit_logits"]
                    den = v[a]-v[z]-b["digit_logits"][a]+b["digit_logits"][z]
                eligible = all(clean[pid,l][1] for pid in (j["source"],j["target"],ref) if pid for l in LANGS)
                vals = effect(after,b["digit_logits"],a,z,digits,den,0.001)
                copy = int(after["prediction"]==digits[s["answer"]])
                if copy and pair["pair_type"]=="operation_transfer":
                    vals.update(outcome="source_copy",other_digit=0)
                row = dict(**meta,**group,**vals,pair_id=j["pair_id"],pair_type=pair["pair_type"],
                    source_language=j["source_language"],target_language=lang, source_problem_id=j["source"],
                    target_problem_id=j["target"], source_operation=s["operation"],target_operation=t["operation"],
                    target_operands_reversed=t["operands"][0]>t["operands"][1], eligible=eligible,
                    desired_answer=a, source_copy=copy, denominator=den,
                    desired_vs_source=after["digit_logits"][a]-after["digit_logits"][s["answer"]],
                    changed_operand="a" if s["operands"][0]!=t["operands"][0] else "b",
                    source_desired_position_match=(s["operands"].index(s["answer"])==t["operands"].index(a)
                                                   if a in t["operands"] else None))
                patch.append(row)
                wording[j["layer"],j["component"],meta["head"],j["pair_id"],j["source_language"],lang][family]=row
            if patch:
                task = "operand_change" if meta["position"]=="a" else "operation_transfer"
                directions, contrasts = summarize_head(patch,task,weights)
                for table, values in (("directions",directions),("contrasts",contrasts),
                                      ("reversals",summarize_reversals(patch,task,weights))):
                    tables[table].extend(dict(r,family=family,component=meta["component"]) for r in values)
                tables["interchange"].extend(patch)
    differences = defaultdict(list)
    for (family,pos,lang,target), heads in ablated.items():
        site = next(s for s in design["sites"] if s["position"]==pos)
        for group in [(h,) for h in site["heads"]] + [tuple(site["heads"])]:
            r = heads[group]
            controls = [heads[tuple(g)] for g in site["random_sets"][str(len(group))]]
            differences[family,pos,lang,group].append(dict(r, **{
                k:r[k]-mean(c[k] for c in controls) for k in ("accuracy_loss_pp","margin_loss")}))
    for (family,pos,lang,group), records in differences.items():
        for metric in ("accuracy_loss_pp","margin_loss"):
            v=np.array([r[metric] for r in records])
            tables["specificity"].append(dict(family=family,position=pos,language=lang,heads=str(group),
                metric=metric, n=len(v),candidate_minus_random=float(v.mean()),**weights.interval(records,v)))
    for key, families in wording.items():
        a,b = (families[f] for f in FAMILIES)
        tables["wording"].append(dict(layer=key[0],component=key[1],head=key[2],pair_id=key[3],
            source_language=key[4],target_language=key[5],pair_type=a["pair_type"],both_eligible=a["eligible"] and b["eligible"],
            hit_difference=b["desired_hit"]-a["desired_hit"],
            raw_difference=b["raw_effect"]-a["raw_effect"] if a["raw_effect"] is not None else None))
    counts = frozen["preflight"]["logical_counts"]
    for name,expected in (("baseline",counts["clean"]),("interchange",counts["interchange"]+counts["copy_control"]),
                          ("ablation",counts["resample"])):
        if len(tables[name])!=expected:
            raise ValueError(f"Incomplete {name} table")
    for name,records in tables.items():
        write_file(out/(name+".csv"),csv_bytes(records))
    return {name:len(records) for name,records in tables.items()}
