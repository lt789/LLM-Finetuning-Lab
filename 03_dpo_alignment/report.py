"""离线生成 DPO 评估报告。无须加载模型。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

if __package__:
    from .analysis_rules import METRICS, LOW, CHANGE, pair, summary
else:
    from analysis_rules import METRICS, LOW, CHANGE, pair, summary

ROOT = Path(__file__).resolve().parent / "outputs"
NOTE = ("每项分母为当前集合全部题数，分类表使用该类别全部题数。每条偏好对计一次，不按 pair_id 去重。"
        "变化为微调后减微调前的百分点。改善和退步默认按三字段全对判断。"
        "新百分数只检查回答里有而问题中没有的百分数字符串，需人工核查，不等于幻觉。")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collect(run):
    meta = load(run/"adapter"/"training.json")
    groups = []
    for path in sorted(run.iterdir(), key=lambda p: (p.name.startswith("eval"), len(p.name), p.name)):
        if not re.fullmatch(r"(eval|validation)(_\d+)?", path.name):
            continue
        if not all((path/name).is_file() for name in ["before.json", "after.json"]):
            continue
        a, b = load(path/"before.json"), load(path/"after.json")
        rows = [pair(x, y) for x, y in zip(a, b, strict=True)]
        cats = {}
        for r in rows:
            cats.setdefault(r["cat"], []).append(r)
        categories = {c: dict(n=len(items), counts=summary(items)) for c, items in sorted(cats.items())}
        groups.append(dict(run=run.name, split=path.name, meta=meta, n=len(rows), rows=rows,
                           counts=summary(rows), categories=categories,
                           changes=dict(Counter(r["tags"][0] for r in rows))))
    return groups


def rates(group, key):
    a, b = group["counts"][key]
    n = group["n"]
    return a/n, b/n, (b-a)/n


def label(g):
    return g["run"] + " / " + g["split"]


def loss_data(meta):
    history = meta["loss"]
    size, remainder = divmod(len(history), meta["epochs"])
    for i, v in enumerate(history):
        window = history[max(0, i-9):i+1]
        epoch = None if remainder else i//size+1
        avg = None if remainder else sum(history[(epoch-1)*size:epoch*size])/size
        yield [i+1, epoch, v, sum(window)/len(window), avg]


def describe(g):
    m = g["meta"]
    return (f"{m['model']} · Rank {m['rank']} · {m['epochs']} 轮 · lr {m['lr']} · β {m.get('beta','—')} · "
            f"{m['seconds']:.1f} 秒 · {round(m['peak_MiB']) if m['peak_MiB'] else '—'} MiB · {g['n']} 题")


def display(g):
    print("\n", label(g), describe(g))
    print("指标                      微调前       微调后     变化(百分点)")
    for k, (name, _) in METRICS.items():
        a,b,d = rates(g,k)
        sign = "↑" if d>0 else "↓" if d<0 else "·"
        row = name.ljust(24-len(name))+f"{a:9.2%}    {b:9.2%}    {sign} {d*100:+.2f}"
        if d and sys.stdout.isatty():
            color = 32 if (d>0) != (k in LOW) else 31
            row = f"\033[{color}m{row}\033[0m"
        print(row)
    if rates(g,"content_exact")[2]>0 and rates(g,"format_accuracy")[2]<0:
        print("注意：三字段正确率提升，但三行格式遵循率下降。请筛选“内容对但格式错”。")
    print("三字段全对变化", " / ".join(f"{name} {g['changes'].get(name,0)}" for name in CHANGE))
    print("疑似多余输出和重复字段越低越好，其余越高越好。")


def markdown(groups):
    lines = ["# DPO 评估报告", "", NOTE]
    for g in groups:
        lines += ["", "## "+label(g), "", describe(g), "",
                  " · ".join(f"{k} {g['changes'].get(k,0)}" for k in CHANGE), "",
                  "|指标|微调前|微调后|变化（百分点）|改善题数|退步题数|","|---|---:|---:|---:|---:|---:|"]
        for k,(name,_) in METRICS.items():
            a,b,d = rates(g,k)
            x,y = g["counts"][k]
            gain,loss = transitions(g,k)
            lines.append(f"|{name}|{x}/{g['n']} ({a:.1%})|{y}/{g['n']} ({b:.1%})|{100*d:+.2f}|{gain}|{loss}|")
        lines += ["", "### 分类对照（微调前 → 微调后）", "",
                  "|类别|题数|偏好命中|三字段全对|三行格式合规|", "|---|---:|---:|---:|---:|"]
        for cat, c in g["categories"].items():
            cells = [f"{a:.1%} → {b:.1%}" for a,b,_ in (rates(c,k) for k in ("preferred","content_exact","format_accuracy"))]
            lines.append(f"|{cat}|{c['n']}|"+"|".join(cells)+"|")
    lines += ["", "## 指标定义", ""]+[f"- **{name}** ({k}) {'↓' if k in LOW else '↑'}　{rule}" for k,(name,rule) in METRICS.items()]
    return "\n".join(lines)+"\n"


def transitions(g, key):
    delta = [(int(r["y"][key])-int(r["x"][key]))*(-1 if key in LOW else 1) for r in g["rows"]]
    return delta.count(1), delta.count(-1)


def generate(groups, dest, stem="report"):
    if not groups:
        raise ValueError("找不到完整的 before.json 和 after.json")
    dest.mkdir(exist_ok=True)
    data = dict(groups=groups, metrics=METRICS, low=sorted(LOW), note=NOTE)
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    (dest/(stem+".html")).write_text(page.replace("__DATA__",payload), encoding="utf8")
    if stem=="report":
        (dest/"report.md").write_text(markdown(groups), encoding="utf8")
    if __package__:
        from .workbook import export
    else:
        from workbook import export
    export(groups, dest/(stem+".xlsx"), METRICS, LOW, NOTE, loss_data)
    print("报告已生成", dest/(stem+".html"))


def build(run):
    groups = collect(run)
    for g in groups:
        display(g)
    generate(groups, run/"reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="实验目录名")
    args = parser.parse_args()
    build(ROOT/args.run)
