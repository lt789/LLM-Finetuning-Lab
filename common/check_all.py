"""一次导入依赖，在同一进程中逐项验证。"""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("check", "smoke"):
        raise SystemExit("请使用 check 或 smoke。正式训练请单独运行各项目。")
    root = Path(__file__).resolve().parents[1]
    for path in sorted(root.glob("0*/run.py")):
        print(path.parent.name, flush=True)
        sys.argv[0] = str(path)
        runpy.run_path(str(path), run_name="__main__")

