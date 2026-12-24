"""星舟身份训练、评估和推理入口。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import grade, summarize


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "common"))
    from lab import main
    main(HERE, grade, extra_test=HERE.parent / "common" / "generalization.jsonl", summarize=summarize)

