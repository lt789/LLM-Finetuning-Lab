"""可复核的字段评分，所有比率均以选定集合或分类的全部样本为分母。"""
import re
import unicodedata
from collections import Counter

FIELDS = ("任务", "方法", "准确率")
LABEL = re.compile(r"(任务|方法|准确率)\s*:")
METRICS = {
    "preferred": ("偏好命中", "给定同一问题，模型对 chosen 的总对数概率高于 rejected。平局不计。反映二选一偏好，不保证生成正确。"),
    "exact": ("严格全文匹配", "保存的整段回答与 chosen 逐字符一致，含标点、空格和换行。"),
    "accuracy_line": ("准确率行匹配", "回答中任意一整行等于 chosen 最后一行。可漏掉单行合并答案，也可能放过矛盾的多行。"),
    "normalized_exact": ("规范化全文匹配", "统一全半角、换行、字段冒号附近空格和行首尾空格，字段前的顿号、逗号或分号按换行处理。仍要求字段顺序一致。"),
    "task_accuracy": ("任务正确", "任务字段仅出现一次且值与参考一致。去除空白并统一全半角，同义词不自动等价。"),
    "method_accuracy": ("方法正确", "方法字段仅出现一次且规范化后与参考一致。简称、释义或额外修饰可能判错。"),
    "accuracy_value": ("准确率值正确", "准确率字段仅出现一次，去空白、统一全半角后与参考一致。含百分号、变化方向、精度或“未报告”，不做数值近似。"),
    "content_exact": ("三字段全对", "同一道题的任务、方法、准确率三个值都正确。允许顺序或分行不同，另列的额外文字单独计分。"),
    "format_accuracy": ("三行格式合规", "恰好三行，依次为任务、方法、准确率，冒号中英文均可，每项非空且各出现一次。只检查结构。"),
    "extra_output_rate": ("疑似多余输出", "存在独立非字段文本、首字段前文字、重复字段或另加标签。字段值内部的解释可能漏检。"),
    "duplicate_field_rate": ("重复字段", "任一目标标签重复出现，即使值相同也标记。该字段按不正确计。"),
}
LOW = {"extra_output_rate", "duplicate_field_rate"}
CHANGE = ["均未命中", "改善", "退步", "保持命中"]


def normalized(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[、,;][ \t]*(?=(任务|方法|准确率)[ \t]*:)", "\n", text)
    text = re.sub(r"(任务|方法|准确率)[ \t]*:[ \t]*", r"\1:", text)
    return "\n".join(line.strip() for line in text.strip().splitlines())


def fields(text):
    values = {}
    extra = duplicate = False
    for line in normalized(text).splitlines():
        if not line:
            continue
        label = LABEL.match(line)
        if not label:
            extra = True
            continue
        key = label[1]
        if key in values:
            duplicate = True
            values[key] = None
        else:
            values[key] = re.sub(r"\s+", "", line[label.end():])
        if re.search(r"[\u4e00-\u9fffA-Za-z0-9]+:", line[label.end():]):
            extra = True
    counts = Counter(LABEL.findall(normalized(text)))
    for key, count in counts.items():
        if count > 1:
            duplicate = True
            values[key] = None
    return values, extra or duplicate, duplicate


def score(row):
    text, ref = row["prediction"], row["chosen"]
    vals, extra, duplicate = fields(text)
    expected = fields(ref)[0]
    if not all(expected.get(k) for k in FIELDS):
        raise ValueError("参考字段不完整 " + row["pair_id"])
    task, method, value = [vals.get(k) == expected[k] for k in FIELDS]
    lines = unicodedata.normalize("NFKC", text).splitlines()
    fmt = len(lines) == 3 and not duplicate and all(
        re.fullmatch(k + r"\s*:\s*\S.*", line.strip()) and len(LABEL.findall(line)) == 1
        for k, line in zip(FIELDS, lines))
    return dict(preferred=bool(row["scores"]["preferred"]), exact=text == ref,
                accuracy_line=ref.splitlines()[-1] in text.splitlines(),
                normalized_exact=normalized(text) == normalized(ref),
                task_accuracy=task, method_accuracy=method, accuracy_value=value,
                content_exact=task and method and value, format_accuracy=fmt,
                extra_output_rate=extra, duplicate_field_rate=duplicate)


def pair(a, b):
    if any(a[k] != b[k] for k in ("prompt", "pair_id", "category", "chosen", "rejected")):
        raise ValueError("前后样本未对齐 " + a["pair_id"])
    x, y = score(a), score(b)
    tags = [CHANGE[2*int(x["content_exact"]) + int(y["content_exact"])]]
    if not y["format_accuracy"]:
        tags.append("格式错误")
    if y["content_exact"] and not y["format_accuracy"]:
        tags.append("内容对但格式错")
    if not y["accuracy_value"]:
        tags.append("准确率值错")
    if y["extra_output_rate"]:
        tags.append("多余输出")
    if y["duplicate_field_rate"]:
        tags.append("重复字段")
    if y["preferred"] and not y["content_exact"]:
        tags.append("偏好对但内容错")
    nums = lambda s: set(re.findall(r"\d+(?:\.\d+)?%", normalized(s)))
    if nums(b["prediction"]) - nums(a["prompt"]):
        tags.append("需核查新百分数")
    return dict(id=a["pair_id"], cat=a["category"], prompt=a["prompt"], ref=a["chosen"],
                rejected=a["rejected"], before=a["prediction"], after=b["prediction"],
                x=x, y=y, tags=tags)


def summary(rows):
    if not rows:
        raise ValueError("空评估集")
    return {k: [sum(r[stage][k] for r in rows) for stage in ("x","y")] for k in METRICS}
