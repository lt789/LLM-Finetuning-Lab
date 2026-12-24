"""DPO 偏好训练入口。与项目一的同名评分模块隔离。"""
from importlib import import_module
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import main

evaluation = import_module("03_dpo_alignment.evaluate")

if __name__ == "__main__":
    main(HERE, evaluation.grade, dpo=True, report=evaluation.save_report)
