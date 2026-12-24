"""科研摘要偏好对的评分与逐题报告。"""
import csv
import json
from collections import defaultdict

METRICS = ("preferred", "exact", "accuracy_line")


def grade(row, text):
    target = row["chosen"]
    return {"exact": text == target, "accuracy_line": target.splitlines()[-1] in text.splitlines()}


def save_report(folder, before, after, scores):
    groups = defaultdict(list)
    for a, b in zip(before, after, strict=True):
        if a["prompt"] != b["prompt"]:
            raise ValueError("微调前后题目不一致")
        groups[a["category"]].append((a, b))
    for name, data in (("before", before), ("after", after), ("scores", scores)):
        (folder/f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    columns = [f"{stage}_{key}" for key in METRICS for stage in ("before", "after")]
    with (folder/"answers.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["类别", "pair_id", "问题", "偏好回答", "非偏好回答", "微调前", "微调后", *columns])
        for a, b in zip(before, after):
            writer.writerow([a["category"], a["pair_id"], a["prompt"], a["chosen"], a["rejected"],
                             a["prediction"], b["prediction"],
                             *(int(row["scores"][key]) for key in METRICS for row in (a, b))])
    with (folder/"category_scores.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["类别", "样本数", *columns])
        for category, pairs in sorted(groups.items()):
            rates = [sum(pair[i]["scores"][key] for pair in pairs)/len(pairs)
                     for key in METRICS for i in (0, 1)]
            writer.writerow([category, len(pairs), *rates])
