"""Run a saved project: python -m cte_app.batch input.json --family elastic."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from cte_app.composite_project import display_rows, json_bytes, load_project, report_dict, sweep
from cte_app.homogenization import FAMILIES, HomogenizationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CompModel 多相有效性能批处理")
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--family", choices=list(FAMILIES))
    parser.add_argument("--xi", type=float, default=2.)
    parser.add_argument("--output", type=Path, help="新建结果目录；已存在时拒绝覆盖")
    parser.add_argument("--sweep-phase", type=int, help="扫描相的索引（从 0 开始）")
    parser.add_argument("--points", type=int, default=51)
    parser.add_argument("--device", choices=["auto", "cpu", "cupy", "opencl"], default=None)
    parser.add_argument("--no-gpu", action="store_true", help="禁用 GPU，强制使用 CPU")
    parser.add_argument("--check-backend", action="store_true", help="打印当前计算后端 JSON 并退出")
    args = parser.parse_args(argv)
    chosen_device = "cpu" if args.no_gpu else args.device
    if args.check_backend:
        from cte_app.gpu_backend import get_gpu_backend

        info = get_gpu_backend(chosen_device)
        print(
            json.dumps(
                {
                    "backend": info.backend,
                    "device_name": info.device_name,
                    "supports_fp64": info.supports_fp64,
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.input is None or args.family is None:
        parser.error("the following arguments are required: input, --family")
    try:
        project = load_project(json.loads(args.input.read_text(encoding="utf-8-sig")))
        report = report_dict(project, args.family, args.xi)
        if not any(r["values"] for r in report["results"]):
            raise HomogenizationError("没有可用模型：" + "; ".join(r["reason"] for r in report["results"]))
        scan = (
            sweep(project, args.family, args.sweep_phase, args.points, args.xi, device=chosen_device)
            if args.sweep_phase is not None
            else None
        )
        report_bytes = json_bytes(report)
        output = args.output or Path("results") / ("compmodel_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        output.mkdir(parents=True, exist_ok=False)
        (output / "report.json").write_bytes(report_bytes)
        pd.DataFrame(display_rows(report["results"], project)).to_csv(output / "results.csv", index=False, encoding="utf-8-sig")
        if scan is not None:
            pd.DataFrame(scan).to_csv(output / "sweep_SI.csv", index=False, encoding="utf-8-sig")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"CompModel: {exc}\n")
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
