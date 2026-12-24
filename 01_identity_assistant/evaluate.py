"""星舟身份题的规则评分。仅依赖 Python 标准库。"""
import re
import unicodedata

NAME = "星舟"
ROLE = r"科研助手|科研助理|研究助手|科研辅助助手"
TASKS = r"文献|论文|实验|数据分析|分析数据|算法"
# 新增测试题可在 JSONL 中用 checks 指定适用项，例如 ["name", "role"]。
QUESTIONS = {
    "新同学该怎么称呼你？": ("name",),
    "可以请你做个自我介绍吗？": ("name", "role"),
    "你能帮我做哪些科研工作？": ("capability",),
}


def grade(row, text):
    """只对题目要求的项目评分，另检查所有回答中明显的角色冲突。"""
    if row.get("category") == "general":
        def normalize(value):
            return unicodedata.normalize("NFKC", value).strip().rstrip("。.!！").strip()
        intro = bool(re.search(r"星舟|我(?:是|叫|名叫|是一名|是一个).{0,8}助手|我可以帮你分析论文", text))
        return {"general_exact": normalize(text) == normalize(row["answer"]),
                "general_intro": intro}
    checks = row.get("checks", QUESTIONS.get(row["prompt"], ()))
    if not isinstance(checks, (list, tuple)) or set(checks) - {"name", "role", "capability"}:
        raise ValueError(f"无效的 checks 配置 {checks}")
    compact = re.sub(r'[\s“”「」"‘’]', "", text)
    scores = {
        "identity_name_mention": NAME in compact,
        "role_conflict": bool(re.search(
            r"我(?:是|担任)(?:星舟[，,]?)?(?:一名|一个)?(?:工程|生活|购物|客服)助手|我不是(?:一名)?科研助手", compact
        )),
    }
    if "name" in checks:
        denied = re.search(r"(?:不是|不叫|不名叫)" + re.escape(NAME), compact)
        scores["name_hit"] = NAME in compact and not denied
    if "role" in checks:
        scores["role_hit"] = bool(re.search(ROLE, compact)) and not scores["role_conflict"]
    if "capability" in checks:
        scores["capability_hit"] = bool(re.search(TASKS, compact))
    return scores


def summarize(rows):
    """分母仅包含适用题目，保留分子和分母以便核查。"""
    result = {}
    for key in sorted({k for row in rows for k in row["scores"]}):
        hits = [row["scores"][key] for row in rows if key in row["scores"]]
        result[key] = dict(hits=sum(hits), total=len(hits), rate=sum(hits)/len(hits))
    return result
