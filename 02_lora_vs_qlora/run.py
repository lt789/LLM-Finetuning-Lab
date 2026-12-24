"""LoRA 与 QLoRA 对照。复用项目一的星舟评分规则。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from lab import main
sys.path.insert(0, str(HERE.parent / "01_identity_assistant"))
from evaluate import grade, summarize


if __name__ == "__main__":
    main(HERE, grade, extra_test=HERE.parent / "common" / "generalization.jsonl", summarize=summarize, allow_base=True)

