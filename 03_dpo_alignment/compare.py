"""汇总 DPO 实验中所有已保存的验证和测试结果，无需加载模型。"""
import csv
import json
import re
from pathlib import Path

if __package__:
    from .report import collect, generate
else:
    from report import collect, generate

ROOT = Path(__file__).resolve().parent / "outputs"


def compare(root=ROOT):
    rows = []
    groups = []
    for record in sorted(root.glob("*/adapter/training.json")):
        run = record.parents[1]
        groups.extend(collect(run))
        info = json.loads(record.read_text(encoding="utf8"))
        for path in sorted(run.glob("*/scores.json"), key=lambda p: (p.parent.name.startswith("eval"), len(p.parent.name), p.parent.name)):
            split = path.parent.name
            if not re.fullmatch(r"(validation|eval)(_[0-9]+)?", split):
                continue
            scores = json.loads(path.read_text(encoding="utf8"))
            row = dict(run=run.name, split=split, rank=info["rank"], epochs=info["epochs"],
                       lr=info["lr"], seconds=info["seconds"], peak_MiB=info["peak_MiB"])
            for key in ("preferred", "exact", "accuracy_line"):
                for phase in ("before", "after"):
                    row[f"{phase}_{key}"] = scores[phase][key]
            rows.append(row)
    rows.sort(key=lambda r: (r["epochs"], r["run"]))
    groups.sort(key=lambda g: (g["meta"]["epochs"], g["run"]))
    if not rows:
        raise SystemExit("没有可汇总的实验，请先运行 train。")
    with (root/"comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# DPO 实验对照", "", "点击评估目录查看逐题回答。各项显示微调前 → 微调后。", "",
             "|实验|评估目录|偏好命中|全文匹配|准确率行匹配|", "|---|---|---:|---:|---:|"]
    for row in rows:
        rates = [f"{row['before_'+key]:.1%} → {row['after_'+key]:.1%}"
                 for key in ("preferred", "exact", "accuracy_line")]
        link = f"[{row['split']}]({row['run']}/{row['split']}/answers.csv)"
        lines.append("|" + "|".join([row["run"], link, *rates]) + "|")
    (root/"comparison.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print(root/"comparison.md")
    if groups:
        generate(groups, root, "comparison")


if __name__ == "__main__":
    compare()
