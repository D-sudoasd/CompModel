"""End-to-end GPU vs CPU benchmark suite for compcte (cte_app) on discrete NVIDIA RTX / OpenCL / CPU."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cte_app.composite_project import demo_project  # noqa: E402
from cte_app.gpu_backend import (  # noqa: E402
    evaluate_homogenization_sweep_gpu,
    evaluate_monte_carlo_gpu,
    evaluate_xrd_cte_grid_gpu,
    get_gpu_backend,
    resolve_device_preference,
)
from cte_app.schemas import (  # noqa: E402
    ModelName,
    PhaseInput,
    PhaseRole,
    PlaneFamilyRow,
    ProjectSettings,
    RFactorDefinition,
)

_GPU_DLL_TOKENS = (
    "nvcuda",
    "cudart",
    "nvrtc",
    "cublas",
    "curand",
    "cusolver",
    "cufft",
    "opencl",
)


@dataclass
class BenchmarkRecord:
    workload: str
    requested_device: str
    resolved_backend: str
    device_name: str
    repeats: int
    mean_ms: float
    median_ms: float
    min_ms: float
    std_ms: float
    speedup_vs_cpu: float
    vram_used_mib: float | None
    vram_pool_total_mib: float | None
    max_abs_err: float
    max_rel_err: float
    parity_ok: bool
    note: str = ""


def _list_loaded_gpu_dlls() -> list[str]:
    dlls: list[str] = []
    if sys.platform == "win32":
        from ctypes import wintypes

        psapi = ctypes.WinDLL("psapi")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.EnumProcessModulesEx.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.HMODULE),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.DWORD,
        ]
        psapi.EnumProcessModulesEx.restype = wintypes.BOOL
        psapi.GetModuleFileNameExW.argtypes = [
            wintypes.HANDLE,
            wintypes.HMODULE,
            wintypes.LPWSTR,
            wintypes.DWORD,
        ]
        psapi.GetModuleFileNameExW.restype = wintypes.DWORD

        proc = k32.GetCurrentProcess()
        arr_t = wintypes.HMODULE * 2048
        mods = arr_t()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(proc, mods, ctypes.sizeof(mods), ctypes.byref(needed), 0x03):
            raise RuntimeError("EnumProcessModulesEx failed while inspecting loaded GPU DLLs")
        count = min(2048, needed.value // ctypes.sizeof(wintypes.HMODULE))
        buf = ctypes.create_unicode_buffer(512)
        for idx in range(count):
            if psapi.GetModuleFileNameExW(proc, mods[idx], buf, 512):
                name = buf.value.lower()
                if any(tok in name for tok in _GPU_DLL_TOKENS):
                    dlls.append(buf.value)
    return dlls


def _sync_if_cupy(resolved_backend: str) -> None:
    if resolved_backend == "cupy":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def _vram_stats(resolved_backend: str) -> tuple[float | None, float | None]:
    if resolved_backend != "cupy":
        return None, None
    import cupy as cp

    pool = cp.get_default_memory_pool()
    return pool.used_bytes() / (1024.0**2), pool.total_bytes() / (1024.0**2)


def _err_metrics(arr: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    diff = np.abs(arr - ref)
    max_abs = float(np.nanmax(diff))
    mask = np.abs(ref) > 1e-12
    max_rel = float(np.nanmax(diff[mask] / np.abs(ref[mask]))) if np.any(mask) else 0.0
    return max_abs, max_rel


def _summarize_times(times_s: list[float]) -> tuple[float, float, float, float]:
    ms = np.asarray(times_s, dtype=np.float64) * 1000.0
    return (
        float(np.mean(ms)),
        float(np.median(ms)),
        float(np.min(ms)),
        float(np.std(ms, ddof=1)) if ms.size > 1 else 0.0,
    )


def _run_workload_a(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    proj = demo_project()
    res = evaluate_homogenization_sweep_gpu(
        proj,
        "elastic",
        phase_index=0,
        points=2048,
        xi=2.5,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    out = {
        f"{model_name}_{prop_key}": np.asarray(arr, dtype=np.float64)
        for model_name, props in res["models"].items()
        for prop_key, arr in props.items()
    }
    return out, resolved, str(res["device_name"]), ""


def _run_workload_b(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    p1 = PhaseInput(
        phase_name="beta-Ti",
        role=PhaseRole.MATRIX,
        volume_fraction=0.7,
        Young_modulus_E=65.0,
        Poisson_ratio_nu=0.34,
        r_factor_definition=RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY,
        plane_rows=[
            PlaneFamilyRow(h=1, k=1, l=0, alpha_hkl=9.2, peak_area=120.0, R_factor=8.950358),
            PlaneFamilyRow(h=2, k=0, l=0, alpha_hkl=8.4, peak_area=45.0, R_factor=3.159041),
            PlaneFamilyRow(h=2, k=1, l=1, alpha_hkl=9.6, peak_area=85.0, R_factor=5.412000),
            PlaneFamilyRow(h=2, k=2, l=0, alpha_hkl=8.9, peak_area=30.0, R_factor=2.104000),
        ],
    )
    p2 = PhaseInput(
        phase_name="alpha-pp",
        role=PhaseRole.INCLUSION,
        volume_fraction=0.3,
        Young_modulus_E=95.0,
        Poisson_ratio_nu=0.30,
        r_factor_definition=RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY,
        plane_rows=[
            PlaneFamilyRow(h=1, k=1, l=0, alpha_hkl=-3.5, peak_area=60.0, R_factor=0.341756),
            PlaneFamilyRow(h=0, k=2, l=0, alpha_hkl=14.0, peak_area=35.0, R_factor=0.512000),
            PlaneFamilyRow(h=1, k=1, l=1, alpha_hkl=-1.2, peak_area=52.0, R_factor=0.425000),
            PlaneFamilyRow(h=0, k=2, l=1, alpha_hkl=10.5, peak_area=28.0, R_factor=0.298000),
        ],
    )
    rng = np.random.default_rng(2026)
    pa1 = rng.uniform(30.0, 140.0, size=(512, 4))
    pa2 = rng.uniform(20.0, 90.0, size=(512, 4))
    f1_grid = np.linspace(0.0, 1.0, 512, dtype=np.float64)

    res = evaluate_xrd_cte_grid_gpu(
        p1,
        p2,
        f1_grid=f1_grid,
        peak_areas_1_batch=pa1,
        peak_areas_2_batch=pa2,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    out = {
        "rom": np.asarray(res["rom_SI"], dtype=np.float64),
        "parallel": np.asarray(res["parallel_SI"], dtype=np.float64),
        "turner": np.asarray(res["turner_SI"], dtype=np.float64),
        "kerner": np.asarray(res["kerner_SI"], dtype=np.float64),
    }
    return out, resolved, str(res["device_name"]), ""


def _run_workload_c(dev: str) -> tuple[dict[str, np.ndarray], str, str, str]:
    p1 = PhaseInput(
        phase_name="beta-Ti",
        role=PhaseRole.MATRIX,
        volume_fraction=0.7,
        volume_fraction_sd=0.02,
        Young_modulus_E=65.0,
        E_sd=2.0,
        Poisson_ratio_nu=0.34,
        r_factor_definition=RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY,
        plane_rows=[
            PlaneFamilyRow(
                h=1,
                k=1,
                l=0,
                alpha_hkl=9.2,
                alpha_standard_deviation=0.3,
                peak_area=120.0,
                peak_area_standard_deviation=3.0,
                R_factor=8.950358,
            ),
            PlaneFamilyRow(
                h=2,
                k=0,
                l=0,
                alpha_hkl=8.4,
                alpha_standard_deviation=0.25,
                peak_area=45.0,
                peak_area_standard_deviation=1.5,
                R_factor=3.159041,
            ),
        ],
    )
    p2 = PhaseInput(
        phase_name="alpha-pp",
        role=PhaseRole.INCLUSION,
        volume_fraction=0.3,
        volume_fraction_sd=0.02,
        Young_modulus_E=95.0,
        E_sd=3.0,
        Poisson_ratio_nu=0.30,
        r_factor_definition=RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY,
        plane_rows=[
            PlaneFamilyRow(
                h=1,
                k=1,
                l=0,
                alpha_hkl=-3.5,
                alpha_standard_deviation=0.35,
                peak_area=60.0,
                peak_area_standard_deviation=2.0,
                R_factor=0.341756,
            ),
            PlaneFamilyRow(
                h=0,
                k=2,
                l=0,
                alpha_hkl=14.0,
                alpha_standard_deviation=0.4,
                peak_area=35.0,
                peak_area_standard_deviation=1.2,
                R_factor=0.512000,
            ),
        ],
    )
    settings = ProjectSettings(
        mc_n_samples=100_000,
        mc_seed=2026,
        mc_distribution="truncated_normal",
    )
    res = evaluate_monte_carlo_gpu(
        p1,
        p2,
        settings,
        model=ModelName.KERNER,
        n_samples=100_000,
        seed=2026,
        device=dev,
    )
    resolved = str(res["backend"])
    _sync_if_cupy(resolved)
    dev_name = get_gpu_backend(resolved, require_fp64=True).device_name
    note = "opencl fallback to cpu (no OpenCL MC kernel)" if (dev == "opencl" and resolved == "cpu") else ""
    out = {
        "samples": np.asarray(res["samples"], dtype=np.float64),
        "rejected": np.array([float(res["rejected"])], dtype=np.float64),
    }
    return out, resolved, dev_name, note


def benchmark_workload(
    name: str,
    runner: Any,
    devices: list[str],
    repeats: int,
    rtol: float,
    atol: float,
) -> list[BenchmarkRecord]:
    raw_results: dict[
        str, tuple[list[float], dict[str, np.ndarray], str, str, float | None, float | None, str]
    ] = {}
    for dev in devices:
        info_req = get_gpu_backend(dev, require_fp64=True)
        if info_req.backend == "cupy":
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()

        # Warmup
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _out_w, resolved_backend, dev_name, note = runner(dev)

        times: list[float] = []
        last_out: dict[str, np.ndarray] = {}
        max_pool_used: float | None = None
        max_pool_total: float | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                last_out, resolved_backend, dev_name, note = runner(dev)
            dt = time.perf_counter() - t0
            times.append(dt)
            u_mib, tot_mib = _vram_stats(resolved_backend)
            if u_mib is not None:
                max_pool_used = u_mib if max_pool_used is None else max(max_pool_used, u_mib)
            if tot_mib is not None:
                max_pool_total = tot_mib if max_pool_total is None else max(max_pool_total, tot_mib)

        raw_results[dev] = (times, last_out, resolved_backend, dev_name, max_pool_used, max_pool_total, note)

    if "cpu" not in raw_results:
        cpu_out, _, _, _ = runner("cpu")
        cpu_median_ms = float("nan")
    else:
        cpu_times, cpu_out, *_ = raw_results["cpu"]
        cpu_median_ms = _summarize_times(cpu_times)[1]

    records: list[BenchmarkRecord] = []
    for dev in devices:
        times, out, resolved_backend, dev_name, v_used, v_tot, note = raw_results[dev]
        mean_ms, median_ms, min_ms, std_ms = _summarize_times(times)
        max_abs = 0.0
        max_rel = 0.0
        parity_ok = True
        for key, arr in out.items():
            ref = cpu_out[key]
            a_err, r_err = _err_metrics(arr, ref)
            max_abs = max(max_abs, a_err)
            max_rel = max(max_rel, r_err)
            if not np.allclose(arr, ref, rtol=rtol, atol=atol):
                parity_ok = False
        speedup = (
            (cpu_median_ms / median_ms)
            if (np.isfinite(cpu_median_ms) and median_ms > 0.0)
            else float("nan")
        )
        records.append(
            BenchmarkRecord(
                workload=name,
                requested_device=dev,
                resolved_backend=resolved_backend,
                device_name=dev_name,
                repeats=repeats,
                mean_ms=mean_ms,
                median_ms=median_ms,
                min_ms=min_ms,
                std_ms=std_ms,
                speedup_vs_cpu=speedup,
                vram_used_mib=v_used,
                vram_pool_total_mib=v_tot,
                max_abs_err=max_abs,
                max_rel_err=max_rel,
                parity_ok=parity_ok,
                note=note,
            )
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="compcte E2E GPU vs CPU benchmark suite.")
    parser.add_argument(
        "--repeats", type=int, default=5, help="Timed repetitions per workload/device (default: 5)"
    )
    parser.add_argument(
        "--devices",
        default="cupy,opencl,cpu",
        help="Comma-separated devices to benchmark (e.g. cupy,opencl,cpu or cpu)",
    )
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON benchmark report")
    args = parser.parse_args(argv)

    if int(args.repeats) < 1:
        raise ValueError("--repeats must be >= 1")

    requested = [tok.strip() for tok in str(args.devices).split(",") if tok.strip()]
    if not requested:
        raise ValueError("--devices must contain at least one device token")

    env_pref = resolve_device_preference(None)
    if env_pref == "cpu":
        devices = ["cpu"]
    else:
        devices = [resolve_device_preference(d) for d in requested]
    devices = list(dict.fromkeys(devices))

    all_records: list[BenchmarkRecord] = []
    all_records.extend(
        benchmark_workload(
            "A_homogenization_sweep_points2048",
            _run_workload_a,
            devices,
            int(args.repeats),
            rtol=1e-12,
            atol=1e-15,
        )
    )
    all_records.extend(
        benchmark_workload(
            "B_xrd_cte_grid_M512_Nf512",
            _run_workload_b,
            devices,
            int(args.repeats),
            rtol=1e-12,
            atol=1e-15,
        )
    )
    all_records.extend(
        benchmark_workload(
            "C_monte_carlo_n100000",
            _run_workload_c,
            devices,
            int(args.repeats),
            rtol=1e-12,
            atol=1e-15,
        )
    )

    loaded_dlls = _list_loaded_gpu_dlls()
    print(f"compcte GPU/CPU Benchmark (repeats={args.repeats}, devices={devices})")
    print(f"SYNRAD_GPU={os.environ.get('SYNRAD_GPU', '<unset>')}")
    print(f"LOADED_GPU_DLLS={loaded_dlls}")
    print("-" * 134)
    header = (
        f"{'Workload':36} | {'Req':6} | {'Resolved':8} | {'Median(ms)':10} | {'Mean(ms)':9} | "
        f"{'Speedup':7} | {'VRAM(MiB)':9} | {'MaxAbsErr':10} | {'MaxRelErr':10} | {'Parity':6} | Note"
    )
    print(header)
    print("-" * 134)
    for rec in all_records:
        vram_str = (
            f"{rec.vram_pool_total_mib:9.2f}" if rec.vram_pool_total_mib is not None else "      n/a"
        )
        sp_str = f"{rec.speedup_vs_cpu:6.2f}x" if np.isfinite(rec.speedup_vs_cpu) else "    n/a"
        print(
            f"{rec.workload:36} | {rec.requested_device:6} | {rec.resolved_backend:8} | "
            f"{rec.median_ms:10.3f} | {rec.mean_ms:9.3f} | {sp_str:>7} | {vram_str} | "
            f"{rec.max_abs_err:10.2e} | {rec.max_rel_err:10.2e} | {str(rec.parity_ok):6} | {rec.note}"
        )

    if args.json_out:
        payload = {
            "repeats": int(args.repeats),
            "devices": devices,
            "loaded_gpu_dlls": loaded_dlls,
            "records": [asdict(r) for r in all_records],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if all(r.parity_ok for r in all_records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
