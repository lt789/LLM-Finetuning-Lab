"""从 adapter/training.json 和 eval/scores.json 汇总 CSV 和 Markdown 表格。"""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent / "outputs"
rows = []
metrics = ("name_hit", "role_hit", "capability_hit", "role_conflict", "identity_name_mention",
           "general_exact", "general_intro")
for file in sorted(root.glob("*/adapter/training.json")):
    run = file.parents[1]
    m = json.loads(file.read_text(encoding="utf8"))
    scores_file = run/"eval"/"scores.json"
    if not scores_file.is_file():
        print("缺少评分，跳过", run.name)
        continue
    m.update(json.loads(scores_file.read_text(encoding="utf8")))
    if "role_conflict" not in m["after"]:
        print("跳过非身份实验", run.name)
        continue
    row = {k:m[k] for k in ("mode","rank","trainable","peak_MiB","seconds","device","epochs","lr","model")}
    row.update(run=run.name, last_loss=m["loss"][-1])
    for split in ("before", "after"):
        for key in metrics:
            row[f"{split}_{key}"] = m[split].get(key, {}).get("rate")
    rows.append(row)
if not rows:
    raise SystemExit("还没有可汇总的训练，请先运行 run.py train")
with (root/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
lines = ["|训练目录|方法|Rank|轮数|学习率|训练秒数|峰值 MiB|姓名命中率|角色命中率|能力命中率|角色冲突率|短答匹配前|短答匹配后|疑似自介前|疑似自介后|",
         "|---|---|" + "---:|" * 13]
for r in rows:
    peak = "CPU" if r["peak_MiB"] is None else round(r["peak_MiB"])
    rates = [r[f"after_{key}"] for key in metrics[:4]]
    rates.extend(r[f"{split}_{key}"] for key in ("general_exact", "general_intro") for split in ("before", "after"))
    scores = "|".join("—" if rate is None else f"{rate:.1%}" for rate in rates)
    lines.append(f"|[{r['run']}]({r['run']}/eval/answers.csv)|{r['mode']}|{r['rank']}|{r['epochs']}|{r['lr']}|{r['seconds']:.1f}|{peak}|{scores}|")
report = root/"comparison.md"
if report.exists():
    _, marker, history = report.read_text(encoding="utf8").partition("## 历史对照")
    if marker:
        lines.extend(["", marker + history.rstrip()])
print("\n".join(lines))
(root/"comparison.md").write_text("\n".join(lines), encoding="utf8")

