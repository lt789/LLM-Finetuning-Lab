"""DPO 偏好训练入口。与项目一的同名评分模块隔离。"""
from importlib import import_module
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import main

evaluation = import_module("03_dpo_alignment.evaluate")

def finish(out):
    # 先保存权重与原始记录，再生成可随时重建的报告。
    try:
        import_module("03_dpo_alignment.report").build(out)
    except (ImportError, OSError) as exc:
        print(f"原始结果已保存。报告生成失败 {exc}，可稍后运行 report.py --run {out.name}")


if __name__ == "__main__":
    main(HERE, evaluation.grade, dpo=True, report=evaluation.save_report, finish=finish)
