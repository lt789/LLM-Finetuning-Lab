import json


def grade(row, text):
    gold = json.loads(row["answer"])
    try:
        obj = json.loads(text)
    except ValueError:
        obj = None
    valid = isinstance(obj, dict)
    return {"json": valid, "sentiment": valid and obj.get("情感") == gold["情感"],
            "exact": obj == gold}

