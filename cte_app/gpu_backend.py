"""Default-on discrete GPU acceleration for CompModel (cte_app) in float64.

Accelerates:
1. Multi-phase composition, aspect-ratio (xi), and temperature homogenization
   sweeps (Voigt, Reuss, Hill, Hashin-Shtrikman-Walpole, Mori-Tanaka,
   Halpin-Tsai, ROM, Parallel, Turner, Kerner, Maxwell, thermal/transport).
2. XRD R-factor diffraction-intensity weighted phase CTE & two-phase composite
   phase-fraction / R-factor / temperature grids.
3. Batched Monte Carlo uncertainty propagation over XRD + composite CTE models.

All internal units strictly follow SI (CTE in 1/K, moduli in Pa). Volume-fraction
sum == 1, explicit Kerner/Mori-Tanaka/Halpin-Tsai/Maxwell matrix-inclusion role
checks, and temperature extrapolation guards are strictly enforced.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import threading
from typing import Any
import warnings

import numpy as np
from scipy import stats

from cte_app.composite_models import (
    CompositeModelError,
    resolve_elastic_properties,
)
from cte_app.homogenization import (
    FAMILIES,
    Composite,
    HomogenizationError,
    _elastic,
    _matrix_pair,
    _required,
    volume_fractions,
)
from cte_app.schemas import (
    ModelName,
    PhaseInput,
    PhaseRole,
    ProjectSettings,
    RFactorDefinition,
    TemperaturePoint,
)
from cte_app.temperature import TempAlphaSeries, interpolate_alpha, table_to_si
from cte_app.units import alpha_to_si, modulus_to_si

_DEVICE_OVERRIDE: ContextVar[str | None] = ContextVar("compcte_device_override", default=None)

_CPU_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_AUTO_TOKENS = frozenset({"1", "true", "yes", "on", "auto", "gpu"})
_CUPY_TOKENS = frozenset({"cuda", "cupy"})
_OPENCL_TOKENS = frozenset({"opencl", "cl"})
_OPENCL_CACHE_MAX = 8
_OPENCL_CACHE_LOCK = threading.RLock()


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    cls_name = type(exc).__name__.lower()
    mod_name = type(exc).__module__.lower()
    msg = str(exc).lower()
    if "outofmemory" in cls_name or "out_of_memory" in cls_name:
        return True
    if "cupy" in mod_name and (
        "out of memory" in msg or "memoryallocation" in cls_name or "cudaerroroutofmemory" in msg
    ):
        return True
    if "pyopencl" in mod_name and (
        "mem_object_allocation_failure" in msg
        or "out_of_resources" in msg
        or "out_of_host_memory" in msg
    ):
        return True
    return False


def _free_cupy_pool(cp_mod: Any) -> None:
    get_pool = getattr(cp_mod, "get_default_memory_pool", None)
    if callable(get_pool):
        try:
            get_pool().free_all_blocks()
        except Exception:
            pass


@dataclass(frozen=True)
class GPUBackendInfo:
    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    platform_index: int | None = None
    device_index: int | None = None
    vendor_id: int = 0
    compute_units: int = 0
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    host_unified_memory: bool = False
    supports_fp64: bool = True


@contextmanager
def device_context(device: str | None):
    """Temporarily override compute device (``auto``, ``cpu``, ``cupy``, ``opencl``)."""
    if device is not None:
        resolve_device_preference(device)
    token = _DEVICE_OVERRIDE.set(device)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def resolve_device_preference(device: str | None = None) -> str:
    raw = device
    if raw is None:
        raw = _DEVICE_OVERRIDE.get()
    if raw is None:
        for env_name in ("COMPCTE_DEVICE", "COMPMODEL_DEVICE", "SYNRAD_GPU"):
            val = os.environ.get(env_name)
            if val is not None and val.strip():
                raw = val
                break
    if raw is None:
        return "auto"
    token = str(raw).strip().lower()
    if token in _CPU_TOKENS:
        return "cpu"
    if token in _AUTO_TOKENS:
        return "auto"
    if token in _CUPY_TOKENS:
        return "cupy"
    if token in _OPENCL_TOKENS:
        return "opencl"
    raise ValueError(
        f"Unsupported device preference {raw!r}; expected one of 'auto', 'cpu', 'cupy', or 'opencl'."
    )


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs first; never prefer unified-memory iGPUs (gfx1036)."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cu = int(getattr(device, "max_compute_units", 0) or 0)
    mem = int(getattr(device, "global_mem_size", 0) or 0)

    is_nvidia = (
        vendor_id == 0x10DE
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
        or "TESLA" in dev_name
        or "QUADRO" in dev_name
    )
    is_igpu = (
        "GFX1036" in dev_name
        or "RADEON(TM) GRAPHICS" in dev_name
        or "UHD GRAPHICS" in dev_name
        or "IRIS" in dev_name
    )
    is_discrete = (not unified) and (not is_igpu) and (cu > 2 or is_nvidia)
    return (
        1 if (is_nvidia and is_discrete) else 0,
        1 if is_discrete else 0,
        1 if is_nvidia else 0,
        cu,
        mem if is_discrete else min(mem, 4 * 1024**3),
    )


def _device_supports_fp64(device: Any) -> bool:
    if int(getattr(device, "double_fp_config", 0) or 0) != 0:
        return True
    exts = str(getattr(device, "extensions", "") or "")
    return "cl_khr_fp64" in exts or "cl_amd_fp64" in exts


def select_opencl_device(
    *,
    require_fp64: bool = True,
    platforms: list[Any] | None = None,
    strict: bool = False,
) -> tuple[int, int, GPUBackendInfo] | None:
    if platforms is None:
        try:
            import pyopencl as cl

            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except Exception as exc:
            if strict:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    f"OpenCL backend requested explicitly, but initialization failed: {exc}"
                ) from exc
            if not isinstance(exc, ImportError):
                warnings.warn(f"OpenCL probe failed ({exc}); falling back.", RuntimeWarning, stacklevel=2)
            return None
    else:
        gpu_type = None

    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = (
                plat.get_devices(device_type=gpu_type)
                if gpu_type is not None
                else plat.get_devices()
            )
        except Exception:
            continue
        for d_idx, dev in enumerate(devs):
            fp64 = _device_supports_fp64(dev)
            if require_fp64 and not fp64:
                continue
            rank = score_opencl_device(plat, dev)
            mem = int(getattr(dev, "global_mem_size", 0) or 0)
            info = GPUBackendInfo(
                backend="opencl",
                device_name=str(getattr(dev, "name", "OpenCL GPU")).strip(),
                platform_name=str(getattr(plat, "name", "")).strip(),
                platform_index=p_idx,
                device_index=d_idx,
                vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                vram_total_bytes=mem,
                vram_free_bytes=int(mem * 0.8),
                host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                supports_fp64=fp64,
            )
            candidates.append((rank, -p_idx, -d_idx, info))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    assert best.platform_index is not None and best.device_index is not None
    return best.platform_index, best.device_index, best


def _probe_cupy(*, strict: bool = False) -> GPUBackendInfo | None:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            if strict:
                raise RuntimeError("CuPy backend requested explicitly, but no CUDA device was found.")
            return None
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"CUDA GPU")
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        return GPUBackendInfo(
            backend="cupy",
            device_name=name,
            platform_name="NVIDIA CUDA",
            platform_index=0,
            device_index=dev_id,
            vendor_id=0x10DE,
            compute_units=int(props.get("multiProcessorCount", 0) or 0),
            vram_total_bytes=int(total_b),
            vram_free_bytes=int(free_b),
            host_unified_memory=bool(props.get("integrated", 0)),
            supports_fp64=True,
        )
    except Exception as exc:
        if strict:
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(
                f"CuPy backend requested explicitly, but initialization failed: {exc}"
            ) from exc
        if not isinstance(exc, ImportError):
            warnings.warn(f"CuPy probe failed ({exc}); falling back.", RuntimeWarning, stacklevel=2)
        return None


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    if pref == "cupy":
        cu = _probe_cupy(strict=True)
        assert cu is not None
        return cu
    if pref == "opencl":
        cl_sel = select_opencl_device(require_fp64=require_fp64, strict=True)
        if cl_sel is None:
            raise RuntimeError(
                "OpenCL FP64 backend requested explicitly, but no suitable OpenCL GPU device was found."
            )
        return cl_sel[2]
    cu = _probe_cupy(strict=False)
    if cu is not None:
        return cu
    cl_sel = select_opencl_device(require_fp64=require_fp64, strict=False)
    if cl_sel is not None:
        return cl_sel[2]
    return GPUBackendInfo(backend="cpu", device_name="CPU fallback")


def estimate_vram_batch_size(
    bytes_per_row: int = 256,
    *,
    device: str | None = None,
    vram_fraction: float = 0.65,
    min_batch: int = 1024,
    max_batch: int = 4_194_304,
) -> int:
    item_b = max(32, int(bytes_per_row))
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu" or info.vram_free_bytes <= 0:
        budget = 512 * 1024 * 1024
    else:
        budget = int(min(info.vram_free_bytes, 16 * 1024**3) * float(vram_fraction))
    return max(int(min_batch), min(int(max_batch), budget // item_b))


# ---------------------------------------------------------------------------
# OpenCL C float64 kernels for multiphase homogenization & 2-phase CTE grids
# ---------------------------------------------------------------------------

_OPENCL_CACHE: dict[tuple[int, int], tuple[Any, Any, Any, threading.RLock]] = {}

_OPENCL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

__kernel void elastic_multiphase_f64(
    __global const double* F,      // (N, P) volume fractions
    __global const double* K,      // (P,)
    __global const double* G,      // (P,)
    const int n_rows,
    const int n_phases,
    __global double* out_kv,
    __global double* out_gv,
    __global double* out_kr,
    __global double* out_gr,
    __global double* out_k_hsl,
    __global double* out_g_hsl,
    __global double* out_k_hsu,
    __global double* out_g_hsu
) {
    const int i = get_global_id(0);
    if (i >= n_rows) return;
    const int base = i * n_phases;

    double kv = 0.0, gv = 0.0, inv_kr = 0.0, inv_gr = 0.0;
    double k_min = 1.0e300, k_max = -1.0e300;
    double g_min = 1.0e300, g_max = -1.0e300;

    for (int p = 0; p < n_phases; ++p) {
        const double fp = F[base + p];
        if (fp > 0.0) {
            const double kp = K[p];
            const double gp = G[p];
            kv += fp * kp;
            gv += fp * gp;
            inv_kr += fp / kp;
            inv_gr += fp / gp;
            if (kp < k_min) k_min = kp;
            if (kp > k_max) k_max = kp;
            if (gp < g_min) g_min = gp;
            if (gp > g_max) g_max = gp;
        }
    }

    const double s_kl = 4.0 * g_min / 3.0;
    const double z_l = g_min * (9.0 * k_min + 8.0 * g_min) / (6.0 * (k_min + 2.0 * g_min));
    const double s_ku = 4.0 * g_max / 3.0;
    const double z_u = g_max * (9.0 * k_max + 8.0 * g_max) / (6.0 * (k_max + 2.0 * g_max));

    double inv_k_hsl = 0.0, inv_g_hsl = 0.0, inv_k_hsu = 0.0, inv_g_hsu = 0.0;
    for (int p = 0; p < n_phases; ++p) {
        const double fp = F[base + p];
        if (fp > 0.0) {
            const double kp = K[p];
            const double gp = G[p];
            inv_k_hsl += fp / (kp + s_kl);
            inv_g_hsl += fp / (gp + z_l);
            inv_k_hsu += fp / (kp + s_ku);
            inv_g_hsu += fp / (gp + z_u);
        }
    }

    out_kv[i] = kv;
    out_gv[i] = gv;
    out_kr[i] = 1.0 / inv_kr;
    out_gr[i] = 1.0 / inv_gr;
    out_k_hsl[i] = (1.0 / inv_k_hsl) - s_kl;
    out_g_hsl[i] = (1.0 / inv_g_hsl) - z_l;
    out_k_hsu[i] = (1.0 / inv_k_hsu) - s_ku;
    out_g_hsu[i] = (1.0 / inv_g_hsu) - z_u;
}

__kernel void two_phase_cte_grid_f64(
    __global const double* a1,     // (M,)
    __global const double* a2,     // (M,)
    __global const double* f1,     // (N_f,)
    const double E1,
    const double E2,
    const double K1,
    const double K2,
    const double Gm,
    const int role_mode,           // 0=none, 1=(p1=matrix,p2=inc), 2=(p2=matrix,p1=inc)
    const int m_rows,
    const int n_f,
    __global double* out_rom,
    __global double* out_par,
    __global double* out_tur,
    __global double* out_ker
) {
    const int gid = get_global_id(0);
    if (gid >= m_rows * n_f) return;
    const int r = gid / n_f;
    const int c = gid - r * n_f;

    const double al1 = a1[r];
    const double al2 = a2[r];
    const double vf1 = f1[c];
    const double vf2 = 1.0 - vf1;

    out_rom[gid] = vf1 * al1 + vf2 * al2;
    if (E1 > 0.0 && E2 > 0.0) {
        out_par[gid] = (vf1 * E1 * al1 + vf2 * E2 * al2) / (vf1 * E1 + vf2 * E2);
    } else {
        out_par[gid] = 0.0 / 0.0;
    }
    if (K1 > 0.0 && K2 > 0.0) {
        out_tur[gid] = (vf1 * K1 * al1 + vf2 * K2 * al2) / (vf1 * K1 + vf2 * K2);
    } else {
        out_tur[gid] = 0.0 / 0.0;
    }
    if (role_mode == 1 && K1 > 0.0 && K2 > 0.0 && Gm > 0.0) {
        const double tm = K1 / (3.0 * K1 + 4.0 * Gm);
        const double ti = K2 / (3.0 * K2 + 4.0 * Gm);
        out_ker[gid] = (al1 * vf1 * tm + al2 * vf2 * ti) / (vf1 * tm + vf2 * ti);
    } else if (role_mode == 2 && K1 > 0.0 && K2 > 0.0 && Gm > 0.0) {
        const double tm = K2 / (3.0 * K2 + 4.0 * Gm);
        const double ti = K1 / (3.0 * K1 + 4.0 * Gm);
        out_ker[gid] = (al2 * vf2 * tm + al1 * vf1 * ti) / (vf2 * tm + vf1 * ti);
    } else {
        out_ker[gid] = 0.0 / 0.0;
    }
}
"""


def _get_opencl_program(plat_idx: int, dev_idx: int) -> tuple[Any, Any, Any, threading.RLock]:
    key = (plat_idx, dev_idx)
    with _OPENCL_CACHE_LOCK:
        cached = _OPENCL_CACHE.get(key)
        if cached is not None:
            return cached
        import pyopencl as cl

        plat = cl.get_platforms()[plat_idx]
        dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _OPENCL_SRC).build()
        if len(_OPENCL_CACHE) >= _OPENCL_CACHE_MAX:
            _OPENCL_CACHE.pop(next(iter(_OPENCL_CACHE)))
        entry = (ctx, queue, prg, threading.RLock())
        _OPENCL_CACHE[key] = entry
        return entry


def _matmul_maybe_cupy(
    a: np.ndarray,
    b: np.ndarray,
    *,
    use_cupy: bool,
    strict: bool = False,
) -> tuple[np.ndarray, bool]:
    if use_cupy and a.shape[0] > 0:
        m_rows = int(a.shape[0])
        out_shape = (m_rows,) if b.ndim == 1 else (m_rows, int(b.shape[1]))
        out = np.empty(out_shape, dtype=np.float64)
        chunk = m_rows
        pos = 0
        try:
            import cupy as cp

            gb = cp.asarray(b)
            while pos < m_rows:
                end = min(m_rows, pos + chunk)
                try:
                    ga = cp.asarray(a[pos:end])
                    out[pos:end] = cp.asnumpy(ga @ gb)
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if chunk > 1:
                            chunk = max(1, chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy matmul OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        return a @ b, False
                    if strict:
                        raise
                    warnings.warn(
                        f"CuPy matmul failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return a @ b, False
            return out, True
        except Exception as exc:
            if strict and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"CuPy matmul failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
    return a @ b, False


def _kg_to_full_dict(k: np.ndarray, g: np.ndarray) -> dict[str, np.ndarray]:
    denom = 3.0 * k + g
    return {
        "K": k,
        "G": g,
        "E": (9.0 * k * g) / denom,
        "nu": (3.0 * k - 2.0 * g) / (2.0 * denom),
    }


def _validate_and_convert_fractions(project: Composite, frac_mat: np.ndarray) -> np.ndarray:
    """Validate fraction matrix (N, P) in project.basis and convert to volume fractions."""
    volume_fractions(project)
    arr = np.asarray(frac_mat, dtype=np.float64)
    p_count = len(project.phases)
    if arr.ndim != 2 or arr.shape[1] != p_count or arr.shape[0] == 0:
        raise HomogenizationError(f"fraction_matrix 形状必须为 (N, {p_count}) 且 N >= 1。")
    if not np.all(np.isfinite(arr)):
        raise HomogenizationError("各相分数必须为有限数值。")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise HomogenizationError("各相分数必须在 0–1 之间。")
    sums = np.sum(arr, axis=1)
    bad = np.where(np.abs(sums - 1.0) > 1e-9)[0]
    if bad.size > 0:
        first_sum = float(sums[int(bad[0])])
        raise HomogenizationError(f"分数之和必须为 1，当前为 {first_sum:.12g}；请显式调整。")
    if project.basis == "mass":
        rhos = np.array([_required(p, "rho") for p in project.phases], dtype=np.float64)
        vol = np.where(arr > 0.0, arr / rhos[None, :], 0.0)
        vol /= np.sum(vol, axis=1, keepdims=True)
        return np.ascontiguousarray(vol, dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def build_phase_sweep_fractions(
    project: Composite,
    phase_index: int,
    points: int = 501,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (points, P) volume-fraction grid sweeping phase_index while preserving other ratios."""
    base_vf = volume_fractions(project)
    if (
        isinstance(phase_index, bool)
        or not isinstance(phase_index, int)
        or not 0 <= phase_index < len(base_vf)
    ):
        raise HomogenizationError("扫描相索引无效。")
    if isinstance(points, bool) or not isinstance(points, int) or points < 2:
        raise HomogenizationError("扫描点数必须为 ≥ 2 的整数。")
    remainder = sum(v for j, v in enumerate(base_vf) if j != phase_index)
    if remainder <= 0.0:
        raise HomogenizationError("其余相体积分数之和必须 > 0，才能保持它们的比例。")

    grid_1d = np.linspace(0.0, 1.0, points, dtype=np.float64)
    F = np.empty((points, len(base_vf)), dtype=np.float64)
    for j, v in enumerate(base_vf):
        if j == phase_index:
            F[:, j] = grid_1d
        else:
            F[:, j] = (1.0 - grid_1d) * (v / remainder)
    return grid_1d, F


def evaluate_homogenization_sweep_gpu(
    project: Composite,
    family: str,
    *,
    fraction_matrix: np.ndarray | None = None,
    phase_index: int = 0,
    points: int = 501,
    xi: float | Sequence[float] | np.ndarray = 2.0,
    temperature_grid_C: Sequence[float] | np.ndarray | None = None,
    phase_alpha_tables: Sequence[Sequence[TemperaturePoint] | TempAlphaSeries] | None = None,
    allow_temperature_extrapolation: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate multiphase homogenization sweeps in SI float64 on discrete RTX GPU or CPU."""
    pref = resolve_device_preference(device)
    if family not in FAMILIES:
        raise HomogenizationError(f"未知物理量：{family}")

    if fraction_matrix is None:
        sweep_axis, vf_mat = build_phase_sweep_fractions(project, phase_index, points)
    else:
        vf_mat = _validate_and_convert_fractions(project, fraction_matrix)
        sweep_axis = vf_mat[:, min(max(0, int(phase_index)), vf_mat.shape[1] - 1)]

    n_rows, n_phases = vf_mat.shape
    info = get_gpu_backend(device, require_fp64=True)
    use_gpu = info.backend != "cpu" and (n_rows >= 64 or pref in {"cupy", "opencl"})
    cpu_backend = GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    used_backend = cpu_backend

    models_out: dict[str, dict[str, np.ndarray]] = {}
    unavailable: dict[str, str] = {}

    if family == "elastic":
        # Check elastic properties across phases
        try:
            kg_list = [_elastic(p) for p in project.phases]
            ks = np.array([v[0] for v in kg_list], dtype=np.float64)
            gs = np.array([v[1] for v in kg_list], dtype=np.float64)
        except HomogenizationError as exc:
            for m_name in (
                "Voigt",
                "Reuss",
                "Hill",
                "Hashin–Shtrikman lower",
                "Hashin–Shtrikman upper",
                "Mori–Tanaka",
            ):
                unavailable[m_name] = str(exc)
            ks = gs = None

        if ks is not None and gs is not None:
            done = False
            if use_gpu and info.backend == "cupy":
                kv_np = np.empty(n_rows, dtype=np.float64)
                gv_np = np.empty(n_rows, dtype=np.float64)
                kr_np = np.empty(n_rows, dtype=np.float64)
                gr_np = np.empty(n_rows, dtype=np.float64)
                k_hsl_np = np.empty(n_rows, dtype=np.float64)
                g_hsl_np = np.empty(n_rows, dtype=np.float64)
                k_hsu_np = np.empty(n_rows, dtype=np.float64)
                g_hsu_np = np.empty(n_rows, dtype=np.float64)
                chunk = max(1, min(n_rows, estimate_vram_batch_size(max(128, n_phases * 64), device=device)))
                pos = 0
                try:
                    import cupy as cp

                    gk = cp.asarray(ks)[None, :]
                    gg = cp.asarray(gs)[None, :]
                    while pos < n_rows:
                        end = min(n_rows, pos + chunk)
                        try:
                            gf = cp.asarray(vf_mat[pos:end])
                            active = gf > 0.0

                            kv = cp.sum(gf * gk, axis=1)
                            gv = cp.sum(gf * gg, axis=1)
                            kr = 1.0 / cp.sum(cp.where(active, gf / gk, 0.0), axis=1)
                            gr = 1.0 / cp.sum(cp.where(active, gf / gg, 0.0), axis=1)

                            k_min = cp.min(cp.where(active, gk, cp.inf), axis=1)
                            k_max = cp.max(cp.where(active, gk, -cp.inf), axis=1)
                            g_min = cp.min(cp.where(active, gg, cp.inf), axis=1)
                            g_max = cp.max(cp.where(active, gg, -cp.inf), axis=1)

                            s_kl = 4.0 * g_min / 3.0
                            z_l = g_min * (9.0 * k_min + 8.0 * g_min) / (6.0 * (k_min + 2.0 * g_min))
                            s_ku = 4.0 * g_max / 3.0
                            z_u = g_max * (9.0 * k_max + 8.0 * g_max) / (6.0 * (k_max + 2.0 * g_max))

                            k_hsl = (
                                1.0 / cp.sum(cp.where(active, gf / (gk + s_kl[:, None]), 0.0), axis=1)
                            ) - s_kl
                            g_hsl = (
                                1.0 / cp.sum(cp.where(active, gf / (gg + z_l[:, None]), 0.0), axis=1)
                            ) - z_l
                            k_hsu = (
                                1.0 / cp.sum(cp.where(active, gf / (gk + s_ku[:, None]), 0.0), axis=1)
                            ) - s_ku
                            g_hsu = (
                                1.0 / cp.sum(cp.where(active, gf / (gg + z_u[:, None]), 0.0), axis=1)
                            ) - z_u

                            kv_np[pos:end], gv_np[pos:end] = cp.asnumpy(kv), cp.asnumpy(gv)
                            kr_np[pos:end], gr_np[pos:end] = cp.asnumpy(kr), cp.asnumpy(gr)
                            k_hsl_np[pos:end], g_hsl_np[pos:end] = cp.asnumpy(k_hsl), cp.asnumpy(g_hsl)
                            k_hsu_np[pos:end], g_hsu_np[pos:end] = cp.asnumpy(k_hsu), cp.asnumpy(g_hsu)
                            pos = end
                        except Exception as exc:
                            if _is_oom_error(exc):
                                _free_cupy_pool(cp)
                                if chunk > 1:
                                    chunk = max(1, chunk // 2)
                                    continue
                                warnings.warn(
                                    f"CuPy elastic sweep OOM at chunk=1 ({exc}); falling back to CPU.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                                done = False
                                break
                            if pref == "cupy":
                                raise
                            warnings.warn(
                                f"CuPy elastic sweep failed ({exc}); falling back to CPU.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            done = False
                            break
                    else:
                        done = True
                        used_backend = info
                except Exception as exc:
                    if pref == "cupy" and not _is_oom_error(exc):
                        raise
                    warnings.warn(
                        f"CuPy elastic sweep failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    done = False

            if (
                not done
                and use_gpu
                and info.backend == "opencl"
                and info.platform_index is not None
                and info.device_index is not None
            ):
                kv_np = np.empty(n_rows, dtype=np.float64)
                gv_np = np.empty(n_rows, dtype=np.float64)
                kr_np = np.empty(n_rows, dtype=np.float64)
                gr_np = np.empty(n_rows, dtype=np.float64)
                k_hsl_np = np.empty(n_rows, dtype=np.float64)
                g_hsl_np = np.empty(n_rows, dtype=np.float64)
                k_hsu_np = np.empty(n_rows, dtype=np.float64)
                g_hsu_np = np.empty(n_rows, dtype=np.float64)
                chunk = max(1, min(n_rows, estimate_vram_batch_size(max(128, n_phases * 64), device=device)))
                pos = 0
                try:
                    import pyopencl as cl

                    ctx, queue, prg, dev_lock = _get_opencl_program(info.platform_index, info.device_index)
                    mf = cl.mem_flags
                    with dev_lock:
                        kern = cl.Kernel(prg, "elastic_multiphase_f64")
                        d_k = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ks)
                        d_g = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=gs)
                        while pos < n_rows:
                            end = min(n_rows, pos + chunk)
                            cur_n = end - pos
                            try:
                                vf_chunk = np.ascontiguousarray(vf_mat[pos:end], dtype=np.float64)
                                d_f = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=vf_chunk)
                                bufs = [cl.Buffer(ctx, mf.WRITE_ONLY, cur_n * 8) for _ in range(8)]
                                block = 128
                                gsize = ((cur_n + block - 1) // block) * block
                                kern(
                                    queue,
                                    (gsize,),
                                    (block,),
                                    d_f,
                                    d_k,
                                    d_g,
                                    np.int32(cur_n),
                                    np.int32(n_phases),
                                    *bufs,
                                )
                                outs = [
                                    np.empty(cur_n, dtype=np.float64)
                                    for _ in range(8)
                                ]
                                for host_a, dev_b in zip(outs, bufs, strict=True):
                                    cl.enqueue_copy(queue, host_a, dev_b)
                                queue.finish()
                                (
                                    kv_np[pos:end],
                                    gv_np[pos:end],
                                    kr_np[pos:end],
                                    gr_np[pos:end],
                                    k_hsl_np[pos:end],
                                    g_hsl_np[pos:end],
                                    k_hsu_np[pos:end],
                                    g_hsu_np[pos:end],
                                ) = outs
                                pos = end
                            except Exception as exc:
                                if _is_oom_error(exc):
                                    if chunk > 1:
                                        chunk = max(1, chunk // 2)
                                        continue
                                    warnings.warn(
                                        f"OpenCL elastic sweep OOM at chunk=1 ({exc}); falling back to CPU.",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                                    done = False
                                    break
                                if pref == "opencl":
                                    raise
                                warnings.warn(
                                    f"OpenCL elastic sweep failed ({exc}); falling back to CPU.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                                done = False
                                break
                        else:
                            done = True
                            used_backend = info
                except Exception as exc:
                    if pref == "opencl" and not _is_oom_error(exc):
                        raise
                    warnings.warn(
                        f"OpenCL elastic sweep failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    done = False

            if not done:
                used_backend = cpu_backend
                active = vf_mat > 0.0
                kv_np = vf_mat @ ks
                gv_np = vf_mat @ gs
                kr_np = 1.0 / np.sum(np.where(active, vf_mat / ks[None, :], 0.0), axis=1)
                gr_np = 1.0 / np.sum(np.where(active, vf_mat / gs[None, :], 0.0), axis=1)
                k_min = np.min(np.where(active, ks[None, :], np.inf), axis=1)
                k_max = np.max(np.where(active, ks[None, :], -np.inf), axis=1)
                g_min = np.min(np.where(active, gs[None, :], np.inf), axis=1)
                g_max = np.max(np.where(active, gs[None, :], -np.inf), axis=1)
                s_kl = 4.0 * g_min / 3.0
                z_l = g_min * (9.0 * k_min + 8.0 * g_min) / (6.0 * (k_min + 2.0 * g_min))
                s_ku = 4.0 * g_max / 3.0
                z_u = g_max * (9.0 * k_max + 8.0 * g_max) / (6.0 * (k_max + 2.0 * g_max))
                k_hsl_np = (
                    1.0 / np.sum(np.where(active, vf_mat / (ks[None, :] + s_kl[:, None]), 0.0), axis=1)
                ) - s_kl
                g_hsl_np = (
                    1.0 / np.sum(np.where(active, vf_mat / (gs[None, :] + z_l[:, None]), 0.0), axis=1)
                ) - z_l
                k_hsu_np = (
                    1.0 / np.sum(np.where(active, vf_mat / (ks[None, :] + s_ku[:, None]), 0.0), axis=1)
                ) - s_ku
                g_hsu_np = (
                    1.0 / np.sum(np.where(active, vf_mat / (gs[None, :] + z_u[:, None]), 0.0), axis=1)
                ) - z_u

            models_out["Voigt"] = _kg_to_full_dict(kv_np, gv_np)
            models_out["Reuss"] = _kg_to_full_dict(kr_np, gr_np)
            models_out["Hill"] = _kg_to_full_dict(0.5 * (kv_np + kr_np), 0.5 * (gv_np + gr_np))
            models_out["Hashin–Shtrikman lower"] = _kg_to_full_dict(k_hsl_np, g_hsl_np)
            models_out["Hashin–Shtrikman upper"] = _kg_to_full_dict(k_hsu_np, g_hsu_np)

            # Mori-Tanaka requires explicit matrix & inclusion
            try:
                m_phase, i_phase, _, _ = _matrix_pair(project.phases, [0.5, 0.5] if n_phases == 2 else [])
                m_idx = 0 if project.phases[0].role == "matrix" else 1
                i_idx = 1 - m_idx
                km, gm = float(ks[m_idx]), float(gs[m_idx])
                ki, gi = float(ks[i_idx]), float(gs[i_idx])
                fm = vf_mat[:, m_idx]
                fi = vf_mat[:, i_idx]
                zm = gm * (9.0 * km + 8.0 * gm) / (6.0 * (km + 2.0 * gm))
                k_mt = km + fi * (ki - km) / (1.0 + fm * (ki - km) / (km + 4.0 * gm / 3.0))
                g_mt = gm + fi * (gi - gm) / (1.0 + fm * (gi - gm) / (gm + zm))
                models_out["Mori–Tanaka"] = _kg_to_full_dict(k_mt, g_mt)
            except HomogenizationError as exc:
                unavailable["Mori–Tanaka"] = str(exc)

        # Halpin-Tsai (scalar xi -> (N,), vector xi -> (N, N_xi))
        try:
            xi_arr = np.asarray(xi, dtype=np.float64)
            if xi_arr.size == 0 or not np.all(np.isfinite(xi_arr)) or np.any(xi_arr <= 0.0):
                raise HomogenizationError("Halpin–Tsai 的 ξ 必须 > 0。")
            m_phase, i_phase, _, _ = _matrix_pair(
                project.phases, [0.5, 0.5] if n_phases == 2 else []
            )
            em = float(_required(m_phase, "E"))
            ei = float(_required(i_phase, "E"))
            i_idx = 0 if project.phases[0].role == "inclusion" else 1
            fi = vf_mat[:, i_idx]
            if xi_arr.ndim == 0:
                xi_v = float(xi_arr)
                eta = (ei / em - 1.0) / (ei / em + xi_v)
                e_ht = em * (1.0 + xi_v * eta * fi) / (1.0 - eta * fi)
            else:
                xi_1d = xi_arr.reshape(-1)
                e_ht = None
                if use_gpu and info.backend == "cupy":
                    e_ht_buf = np.empty((n_rows, xi_1d.size), dtype=np.float64)
                    chunk = max(1, min(n_rows, estimate_vram_batch_size(max(64, xi_1d.size * 16), device=device)))
                    pos = 0
                    try:
                        import cupy as cp

                        g_xi = cp.asarray(xi_1d)[None, :]
                        g_eta = (ei / em - 1.0) / (ei / em + g_xi)
                        while pos < n_rows:
                            end = min(n_rows, pos + chunk)
                            try:
                                g_fi = cp.asarray(fi[pos:end])[:, None]
                                e_ht_buf[pos:end] = cp.asnumpy(
                                    em * (1.0 + g_xi * g_eta * g_fi) / (1.0 - g_eta * g_fi)
                                )
                                pos = end
                            except Exception as exc:
                                if _is_oom_error(exc):
                                    _free_cupy_pool(cp)
                                    if chunk > 1:
                                        chunk = max(1, chunk // 2)
                                        continue
                                    warnings.warn(
                                        f"CuPy Halpin-Tsai OOM at chunk=1 ({exc}); falling back to CPU.",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                                    e_ht_buf = None
                                    break
                                if pref == "cupy":
                                    raise
                                warnings.warn(
                                    f"CuPy Halpin-Tsai failed ({exc}); falling back to CPU.",
                                    RuntimeWarning,
                                    stacklevel=2,
                                )
                                e_ht_buf = None
                                break
                        e_ht = e_ht_buf
                        if e_ht is not None and used_backend.backend == "cpu":
                            used_backend = info
                    except Exception as exc:
                        if pref == "cupy" and not _is_oom_error(exc):
                            raise
                        warnings.warn(
                            f"CuPy Halpin-Tsai failed ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        e_ht = None
                if e_ht is None:
                    eta = (ei / em - 1.0) / (ei / em + xi_1d[None, :])
                    e_ht = em * (1.0 + xi_1d[None, :] * eta * fi[:, None]) / (1.0 - eta * fi[:, None])
            models_out["Halpin–Tsai"] = {"E": e_ht}
        except HomogenizationError as exc:
            unavailable["Halpin–Tsai"] = str(exc)

    elif family == "alpha":
        # Optional temperature grid (N_T, P) or static phase alphas (P,)
        if temperature_grid_C is not None:
            t_grid = np.asarray(temperature_grid_C, dtype=np.float64)
            if t_grid.ndim != 1 or t_grid.size == 0 or not np.all(np.isfinite(t_grid)):
                raise HomogenizationError("temperature_grid_C 必须为一维有限温度数组。")
            if phase_alpha_tables is None or len(phase_alpha_tables) != n_phases:
                raise HomogenizationError("温度扫描需要为每个组成相提供温度-CTE 表。")
            alpha_tp = np.empty((t_grid.size, n_phases), dtype=np.float64)
            for p_idx, tab in enumerate(phase_alpha_tables):
                series = tab if isinstance(tab, TempAlphaSeries) else table_to_si(list(tab))
                alpha_tp[:, p_idx] = interpolate_alpha(
                    series, t_grid, allow_extrapolation=allow_temperature_extrapolation
                )
        else:
            t_grid = None
            alpha_tp = np.array([_required(p, "alpha") for p in project.phases], dtype=np.float64)

        use_cupy_mm = use_gpu and info.backend == "cupy"
        strict_cupy = pref == "cupy"
        used_cupy_any = False
        if t_grid is None:
            rom, u_rom = _matmul_maybe_cupy(vf_mat, alpha_tp, use_cupy=use_cupy_mm, strict=strict_cupy)
        else:
            # 2D (N_T, N_comp) = alpha_tp (N_T, P) @ vf_mat.T (P, N_comp)
            rom, u_rom = _matmul_maybe_cupy(alpha_tp, vf_mat.T, use_cupy=use_cupy_mm, strict=strict_cupy)
        used_cupy_any |= u_rom
        models_out["ROM"] = {"alpha": rom}

        for m_name, mod_key, idx in (("Parallel", "E", 2), ("Turner", "K", 0)):
            try:
                stiff = []
                for p in project.phases:
                    if mod_key in p.properties:
                        if {"E", "nu"} <= p.properties.keys() or {"K", "G"} <= p.properties.keys():
                            _elastic(p)
                        stiff.append(float(p.properties[mod_key]))
                    else:
                        stiff.append(float(_elastic(p)[idx]))
                s_vec = np.asarray(stiff, dtype=np.float64)
                w_mat = vf_mat * s_vec[None, :]
                w_norm = w_mat / np.sum(w_mat, axis=1, keepdims=True)
                if t_grid is None:
                    val, u_m = _matmul_maybe_cupy(w_norm, alpha_tp, use_cupy=use_cupy_mm, strict=strict_cupy)
                else:
                    val, u_m = _matmul_maybe_cupy(alpha_tp, w_norm.T, use_cupy=use_cupy_mm, strict=strict_cupy)
                used_cupy_any |= u_m
                models_out[m_name] = {"alpha": val}
            except HomogenizationError as exc:
                unavailable[m_name] = str(exc)

        # Kerner: STRICT explicit matrix/inclusion check
        try:
            m_phase, i_phase, _, _ = _matrix_pair(
                project.phases, [0.5, 0.5] if n_phases == 2 else []
            )
            km, gm, _ = _elastic(m_phase)
            ki, _, _ = _elastic(i_phase)
            m_idx = 0 if project.phases[0].role == "matrix" else 1
            i_idx = 1 - m_idx
            tm = km / (3.0 * km + 4.0 * gm)
            ti = ki / (3.0 * ki + 4.0 * gm)
            fm = vf_mat[:, m_idx]
            fi = vf_mat[:, i_idx]
            denom = fm * tm + fi * ti
            wm = (fm * tm) / denom
            wi = (fi * ti) / denom
            w_ker = np.empty_like(vf_mat)
            w_ker[:, m_idx] = wm
            w_ker[:, i_idx] = wi
            if t_grid is None:
                ker, u_k = _matmul_maybe_cupy(w_ker, alpha_tp, use_cupy=use_cupy_mm, strict=strict_cupy)
            else:
                ker, u_k = _matmul_maybe_cupy(alpha_tp, w_ker.T, use_cupy=use_cupy_mm, strict=strict_cupy)
            used_cupy_any |= u_k
            models_out["Kerner"] = {"alpha": ker}
        except HomogenizationError as exc:
            unavailable["Kerner"] = str(exc)
        if used_cupy_any:
            used_backend = info

    elif family in {"k", "sigma", "custom"}:
        key = family
        transport = family != "custom"
        x_vec = np.array([_required(p, key) for p in project.phases], dtype=np.float64)
        active = vf_mat > 0.0
        models_out["Arithmetic"] = {key: vf_mat @ x_vec}
        if np.any(x_vec < 0.0):
            unavailable["Harmonic"] = "调和平均不适用于负系数。"
        else:
            zero_active = np.any(active & (x_vec[None, :] == 0.0), axis=1)
            safe_x = np.where(x_vec > 0.0, x_vec, 1.0)
            denom = np.sum(np.where(active & (x_vec[None, :] > 0.0), vf_mat / safe_x[None, :], 0.0), axis=1)
            harm = np.where(zero_active, 0.0, 1.0 / np.where(denom > 0.0, denom, 1.0))
            models_out["Harmonic"] = {key: harm}

        if np.all(x_vec > 0.0):
            models_out["Geometric"] = {key: np.exp(vf_mat @ np.log(x_vec))}
        else:
            unavailable["Geometric"] = "几何平均要求所有参与相系数 > 0。"

        if transport:
            for upper, label in ((False, "Hashin–Shtrikman lower"), (True, "Hashin–Shtrikman upper")):
                if upper:
                    ref = np.max(np.where(active, x_vec[None, :], -np.inf), axis=1)
                else:
                    ref = np.min(np.where(active, x_vec[None, :], np.inf), axis=1)
                shift = 2.0 * ref
                xs = x_vec[None, :] + shift[:, None]
                zero_s = np.any(active & (xs == 0.0), axis=1)
                safe_xs = np.where(xs > 0.0, xs, 1.0)
                inv_s = np.sum(np.where(active & (xs > 0.0), vf_mat / safe_xs, 0.0), axis=1)
                hs_val = np.where(zero_s, 0.0, (1.0 / np.where(inv_s > 0.0, inv_s, 1.0)) - shift)
                models_out[label] = {key: np.maximum(0.0, hs_val)}

            try:
                m_phase, i_phase, _, _ = _matrix_pair(
                    project.phases, [0.5, 0.5] if n_phases == 2 else []
                )
                xm = float(_required(m_phase, key))
                xi_val = float(_required(i_phase, key))
                i_idx = 0 if project.phases[0].role == "inclusion" else 1
                fi = vf_mat[:, i_idx]
                if xm <= 0.0 and not np.all(fi == 1.0):
                    raise HomogenizationError("Maxwell 模型要求连续基体输运系数 > 0。")
                mx = np.where(
                    fi == 1.0,
                    xi_val,
                    xm * (xi_val + 2.0 * xm + 2.0 * fi * (xi_val - xm))
                    / (xi_val + 2.0 * xm - fi * (xi_val - xm)),
                )
                models_out["Maxwell"] = {key: mx}
            except HomogenizationError as exc:
                unavailable["Maxwell"] = str(exc)

    else:  # family == "thermal"
        rhos = np.array([_required(p, "rho") for p in project.phases], dtype=np.float64)
        eff_rho = vf_mat @ rhos
        models_out["Volume density"] = {"rho": eff_rho}
        try:
            cps = np.array([_required(p, "cp") for p in project.phases], dtype=np.float64)
            vol_hc = vf_mat @ (rhos * cps)
            models_out["Mass heat capacity"] = {"rho": eff_rho, "cp": vol_hc / eff_rho}
        except HomogenizationError as exc:
            unavailable["Mass heat capacity"] = str(exc)

    return {
        "family": family,
        "sweep_fractions": sweep_axis,
        "volume_fractions": vf_mat,
        "models": models_out,
        "unavailable_reasons": unavailable,
        "backend": used_backend.backend,
        "device_name": used_backend.device_name,
    }


# ---------------------------------------------------------------------------
# XRD R-factor phase-fraction / R-perturbation / temperature 2D CTE grids
# ---------------------------------------------------------------------------

def _batched_phase_xrd_alphas(
    phase: PhaseInput,
    *,
    peak_areas_batch: np.ndarray | None = None,
    r_factors_batch: np.ndarray | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Compute (M,) phase XRD-weighted CTEs in SI 1/K across M spectra/perturbations."""
    pref = resolve_device_preference(device)
    if phase.use_direct_scalar_cte:
        if phase.direct_alpha is None or not np.isfinite(float(phase.direct_alpha)):
            raise ValueError(f"Phase '{phase.phase_name}': missing or non-finite direct_alpha.")
        val = alpha_to_si(phase.direct_alpha, phase.direct_alpha_unit)
        m = 1
        if peak_areas_batch is not None:
            m = int(np.asarray(peak_areas_batch).shape[0])
        elif r_factors_batch is not None:
            m = int(np.asarray(r_factors_batch).shape[0])
        if m <= 0:
            raise ValueError(f"Phase '{phase.phase_name}': empty XRD batch.")
        get_gpu_backend(device, require_fp64=True)
        return np.full(m, val, dtype=np.float64)

    rows = [r for r in phase.plane_rows if r.enabled]
    if not rows:
        raise ValueError(f"Phase '{phase.phase_name}': no enabled plane rows.")

    alphas_si = np.array([alpha_to_si(r.alpha_hkl, r.alpha_unit) for r in rows], dtype=np.float64)
    if not np.all(np.isfinite(alphas_si)):
        raise ValueError(f"Phase '{phase.phase_name}': non-finite alpha_hkl values.")
    base_pa = np.array([float(r.peak_area) for r in rows], dtype=np.float64)
    base_rf = np.array([float(r.R_factor) for r in rows], dtype=np.float64)

    pa = np.atleast_2d(base_pa if peak_areas_batch is None else np.asarray(peak_areas_batch, dtype=np.float64))
    rf = np.atleast_2d(base_rf if r_factors_batch is None else np.asarray(r_factors_batch, dtype=np.float64))
    if pa.ndim != 2 or rf.ndim != 2 or pa.shape[0] == 0 or rf.shape[0] == 0:
        raise ValueError(f"Phase '{phase.phase_name}': XRD batch arrays must be non-empty 2D.")
    if pa.shape[1] != alphas_si.size or rf.shape[1] != alphas_si.size:
        raise ValueError(
            f"Phase '{phase.phase_name}': XRD batch column count must match enabled plane count ({alphas_si.size})."
        )
    if not np.all(np.isfinite(pa)) or not np.all(np.isfinite(rf)):
        raise ValueError(f"Phase '{phase.phase_name}': peak_area and R_factor must be finite.")
    if pa.shape[0] != rf.shape[0] and pa.shape[0] != 1 and rf.shape[0] != 1:
        raise ValueError(f"Phase '{phase.phase_name}': peak_areas_batch and r_factors_batch batch sizes must match.")
    m_rows = max(pa.shape[0], rf.shape[0])
    if pa.shape[0] == 1 and m_rows > 1:
        pa = np.broadcast_to(pa, (m_rows, alphas_si.size))
    if rf.shape[0] == 1 and m_rows > 1:
        rf = np.broadcast_to(rf, (m_rows, alphas_si.size))

    defn = phase.r_factor_definition
    if defn == RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY:
        if np.any(pa < 0.0) or np.any(rf <= 0.0):
            raise ValueError(f"Phase '{phase.phase_name}': invalid peak_area or non-positive R_factor.")
        ci = pa / rf
    elif defn == RFactorDefinition.MULTIPLICATIVE_CORRECTION:
        if np.any(pa < 0.0) or np.any(rf <= 0.0):
            raise ValueError(f"Phase '{phase.phase_name}': invalid peak_area or non-positive R_factor.")
        ci = pa * rf
    elif defn == RFactorDefinition.ALREADY_CORRECTED_WEIGHT:
        if np.any(pa < 0.0) or np.any(rf <= 0.0):
            raise ValueError(f"Phase '{phase.phase_name}': invalid peak_area or non-positive R_factor.")
        ci = pa.copy()
    elif defn == RFactorDefinition.CUSTOM_WEIGHT:
        cw = np.array(
            [-1.0 if r.custom_weight is None else float(r.custom_weight) for r in rows],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(cw)) or np.any(cw < 0.0):
            raise ValueError(f"Phase '{phase.phase_name}': missing, non-finite, or negative custom_weight.")
        ci = np.broadcast_to(cw[None, :], (m_rows, alphas_si.size))
    else:
        raise ValueError(f"Unknown R factor definition: {defn}")

    tot = np.sum(ci, axis=1)
    if np.any(tot <= 0.0):
        raise ValueError(f"Phase '{phase.phase_name}': sum of corrected intensities must be > 0.")

    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cupy" and (m_rows >= 256 or pref == "cupy"):
        out = np.empty(m_rows, dtype=np.float64)
        chunk = max(1, min(m_rows, estimate_vram_batch_size(max(64, alphas_si.size * 16), device=device)))
        pos = 0
        try:
            import cupy as cp

            g_alphas = cp.asarray(alphas_si)
            while pos < m_rows:
                end = min(m_rows, pos + chunk)
                try:
                    g_ci = cp.asarray(ci[pos:end])
                    g_tot = cp.sum(g_ci, axis=1)
                    out[pos:end] = cp.asnumpy((g_ci @ g_alphas) / g_tot)
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if chunk > 1:
                            chunk = max(1, chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy phase XRD weighting OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        break
                    if pref == "cupy":
                        raise
                    warnings.warn(
                        f"CuPy phase XRD weighting failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break
            else:
                return out
        except Exception as exc:
            if pref == "cupy" and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"CuPy phase XRD weighting failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )

    return (ci @ alphas_si) / tot


def evaluate_xrd_cte_grid_gpu(
    phase1: PhaseInput,
    phase2: PhaseInput,
    *,
    f1_grid: Sequence[float] | np.ndarray,
    f2_grid: Sequence[float] | np.ndarray | None = None,
    peak_areas_1_batch: np.ndarray | None = None,
    r_factors_1_batch: np.ndarray | None = None,
    peak_areas_2_batch: np.ndarray | None = None,
    r_factors_2_batch: np.ndarray | None = None,
    temperature_grid_C: Sequence[float] | np.ndarray | None = None,
    allow_temperature_extrapolation: bool = False,
    volume_fraction_tol: float = 1e-6,
    consistency_tol: float = 0.05,
    prefer: str = "E_nu",
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate 2-phase XRD-weighted or tabular CTE across (M_spectra_or_T, N_f) grids on RTX GPU."""
    pref = resolve_device_preference(device)
    f1 = np.asarray(f1_grid, dtype=np.float64).reshape(-1)
    if f1.size == 0 or not np.all(np.isfinite(f1)):
        raise CompositeModelError("f1_grid must be a non-empty finite 1D array.")
    f2 = (1.0 - f1) if f2_grid is None else np.asarray(f2_grid, dtype=np.float64).reshape(-1)
    if f2.shape != f1.shape or not np.all(np.isfinite(f2)):
        raise CompositeModelError("f2_grid must match f1_grid shape and be finite.")
    if np.any(f1 < 0.0) or np.any(f2 < 0.0):
        raise CompositeModelError("Volume fractions must be non-negative.")
    if np.any(np.abs(f1 + f2 - 1.0) > volume_fraction_tol):
        raise CompositeModelError("Volume fractions must sum to 1.")

    if temperature_grid_C is not None:
        t_arr = np.asarray(temperature_grid_C, dtype=np.float64).reshape(-1)
        if t_arr.size == 0 or not np.all(np.isfinite(t_arr)):
            raise CompositeModelError("temperature_grid_C must be a non-empty finite 1D array.")
        a1 = interpolate_alpha(
            table_to_si(phase1.alpha_table), t_arr, allow_extrapolation=allow_temperature_extrapolation
        )
        a2 = interpolate_alpha(
            table_to_si(phase2.alpha_table), t_arr, allow_extrapolation=allow_temperature_extrapolation
        )
    else:
        a1 = _batched_phase_xrd_alphas(
            phase1, peak_areas_batch=peak_areas_1_batch, r_factors_batch=r_factors_1_batch, device=device
        )
        a2 = _batched_phase_xrd_alphas(
            phase2, peak_areas_batch=peak_areas_2_batch, r_factors_batch=r_factors_2_batch, device=device
        )
        m_rows = max(a1.size, a2.size)
        if a1.size == 1 and m_rows > 1:
            a1 = np.broadcast_to(a1, (m_rows,)).copy()
        if a2.size == 1 and m_rows > 1:
            a2 = np.broadcast_to(a2, (m_rows,)).copy()
        if a1.shape != a2.shape:
            raise CompositeModelError("Batch sizes of phase1 and phase2 XRD inputs must match.")

    e1 = resolve_elastic_properties(phase1, consistency_tol=consistency_tol, prefer=prefer)
    e2 = resolve_elastic_properties(phase2, consistency_tol=consistency_tol, prefer=prefer)
    E1 = float(e1.E) if e1.E is not None and e1.E > 0 else -1.0
    E2 = float(e2.E) if e2.E is not None and e2.E > 0 else -1.0
    K1 = float(e1.K) if e1.K is not None and e1.K > 0 else -1.0
    K2 = float(e2.K) if e2.K is not None and e2.K > 0 else -1.0

    # Strict Kerner matrix/inclusion role gate
    role_mode = 0
    Gm = -1.0
    kerner_reason: str | None = None
    if phase1.role == PhaseRole.MATRIX and phase2.role == PhaseRole.INCLUSION:
        if K1 > 0 and K2 > 0 and e1.G is not None and e1.G > 0:
            role_mode = 1
            Gm = float(e1.G)
        else:
            kerner_reason = "Kerner model requires positive K_m, K_i, and G_m."
    elif phase2.role == PhaseRole.MATRIX and phase1.role == PhaseRole.INCLUSION:
        if K1 > 0 and K2 > 0 and e2.G is not None and e2.G > 0:
            role_mode = 2
            Gm = float(e2.G)
        else:
            kerner_reason = "Kerner model requires positive K_m, K_i, and G_m."
    else:
        kerner_reason = "Kerner model requires explicit matrix and inclusion roles."

    m_rows = a1.size
    n_f = f1.size
    info = get_gpu_backend(device, require_fp64=True)
    use_gpu = info.backend != "cpu" and (m_rows * n_f >= 256 or pref in {"cupy", "opencl"})
    used = info if use_gpu else GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    done = False

    if use_gpu and info.backend == "cupy":
        rom = np.empty((m_rows, n_f), dtype=np.float64)
        par_a = np.empty((m_rows, n_f), dtype=np.float64) if (E1 > 0 and E2 > 0) else None
        tur_a = np.empty((m_rows, n_f), dtype=np.float64) if (K1 > 0 and K2 > 0) else None
        ker_a = np.empty((m_rows, n_f), dtype=np.float64) if role_mode != 0 else None
        chunk_rows = m_rows > 1
        axis_len = m_rows if chunk_rows else n_f
        bytes_per_step = max(64, (n_f if chunk_rows else m_rows) * 40)
        chunk = max(1, min(axis_len, estimate_vram_batch_size(bytes_per_step, device=device)))
        pos = 0
        try:
            import cupy as cp

            if chunk_rows:
                gf1 = cp.asarray(f1)[None, :]
                gf2 = 1.0 - gf1
            else:
                ga1 = cp.asarray(a1)[:, None]
                ga2 = cp.asarray(a2)[:, None]

            while pos < axis_len:
                end = min(axis_len, pos + chunk)
                try:
                    if chunk_rows:
                        ga1 = cp.asarray(a1[pos:end])[:, None]
                        ga2 = cp.asarray(a2[pos:end])[:, None]
                        sl = (slice(pos, end), slice(None))
                    else:
                        gf1 = cp.asarray(f1[pos:end])[None, :]
                        gf2 = 1.0 - gf1
                        sl = (slice(None), slice(pos, end))

                    rom[sl] = cp.asnumpy(gf1 * ga1 + gf2 * ga2)
                    if par_a is not None:
                        par_a[sl] = cp.asnumpy((gf1 * E1 * ga1 + gf2 * E2 * ga2) / (gf1 * E1 + gf2 * E2))
                    if tur_a is not None:
                        tur_a[sl] = cp.asnumpy((gf1 * K1 * ga1 + gf2 * K2 * ga2) / (gf1 * K1 + gf2 * K2))
                    if ker_a is not None:
                        if role_mode == 1:
                            tm, ti = K1 / (3.0 * K1 + 4.0 * Gm), K2 / (3.0 * K2 + 4.0 * Gm)
                            ker_a[sl] = cp.asnumpy((ga1 * gf1 * tm + ga2 * gf2 * ti) / (gf1 * tm + gf2 * ti))
                        else:
                            tm, ti = K2 / (3.0 * K2 + 4.0 * Gm), K1 / (3.0 * K1 + 4.0 * Gm)
                            ker_a[sl] = cp.asnumpy((ga2 * gf2 * tm + ga1 * gf1 * ti) / (gf2 * tm + gf1 * ti))
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if chunk > 1:
                            chunk = max(1, chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy XRD grid OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        done = False
                        break
                    if pref == "cupy":
                        raise
                    warnings.warn(
                        f"CuPy XRD grid failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    done = False
                    break
            else:
                par = par_a
                tur = tur_a
                ker = ker_a
                done = True
        except Exception as exc:
            if pref == "cupy" and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"CuPy XRD grid failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            done = False

    if (
        not done
        and use_gpu
        and info.backend == "opencl"
        and info.platform_index is not None
        and info.device_index is not None
    ):
        rom = np.empty((m_rows, n_f), dtype=np.float64)
        par_a = np.empty((m_rows, n_f), dtype=np.float64)
        tur_a = np.empty((m_rows, n_f), dtype=np.float64)
        ker_a = np.empty((m_rows, n_f), dtype=np.float64)
        chunk_rows = m_rows > 1
        axis_len = m_rows if chunk_rows else n_f
        bytes_per_step = max(64, (n_f if chunk_rows else m_rows) * 40)
        chunk = max(1, min(axis_len, estimate_vram_batch_size(bytes_per_step, device=device)))
        pos = 0
        try:
            import pyopencl as cl

            ctx, queue, prg, dev_lock = _get_opencl_program(info.platform_index, info.device_index)
            mf = cl.mem_flags
            with dev_lock:
                kern = cl.Kernel(prg, "two_phase_cte_grid_f64")
                if chunk_rows:
                    d_f1_const = cl.Buffer(
                        ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(f1, dtype=np.float64)
                    )
                else:
                    d_a1_const = cl.Buffer(
                        ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a1, dtype=np.float64)
                    )
                    d_a2_const = cl.Buffer(
                        ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a2, dtype=np.float64)
                    )

                while pos < axis_len:
                    end = min(axis_len, pos + chunk)
                    try:
                        if chunk_rows:
                            cur_m, cur_nf = end - pos, n_f
                            d_a1 = cl.Buffer(
                                ctx,
                                mf.READ_ONLY | mf.COPY_HOST_PTR,
                                hostbuf=np.ascontiguousarray(a1[pos:end], dtype=np.float64),
                            )
                            d_a2 = cl.Buffer(
                                ctx,
                                mf.READ_ONLY | mf.COPY_HOST_PTR,
                                hostbuf=np.ascontiguousarray(a2[pos:end], dtype=np.float64),
                            )
                            d_f1 = d_f1_const
                            sl = (slice(pos, end), slice(None))
                        else:
                            cur_m, cur_nf = m_rows, end - pos
                            d_a1, d_a2 = d_a1_const, d_a2_const
                            d_f1 = cl.Buffer(
                                ctx,
                                mf.READ_ONLY | mf.COPY_HOST_PTR,
                                hostbuf=np.ascontiguousarray(f1[pos:end], dtype=np.float64),
                            )
                            sl = (slice(None), slice(pos, end))

                        n_tot = cur_m * cur_nf
                        d_rom = cl.Buffer(ctx, mf.WRITE_ONLY, n_tot * 8)
                        d_par = cl.Buffer(ctx, mf.WRITE_ONLY, n_tot * 8)
                        d_tur = cl.Buffer(ctx, mf.WRITE_ONLY, n_tot * 8)
                        d_ker = cl.Buffer(ctx, mf.WRITE_ONLY, n_tot * 8)
                        block = 128
                        gsize = ((n_tot + block - 1) // block) * block
                        kern(
                            queue,
                            (gsize,),
                            (block,),
                            d_a1,
                            d_a2,
                            d_f1,
                            np.float64(E1),
                            np.float64(E2),
                            np.float64(K1),
                            np.float64(K2),
                            np.float64(Gm),
                            np.int32(role_mode),
                            np.int32(cur_m),
                            np.int32(cur_nf),
                            d_rom,
                            d_par,
                            d_tur,
                            d_ker,
                        )
                        c_rom = np.empty((cur_m, cur_nf), dtype=np.float64)
                        c_par = np.empty((cur_m, cur_nf), dtype=np.float64)
                        c_tur = np.empty((cur_m, cur_nf), dtype=np.float64)
                        c_ker = np.empty((cur_m, cur_nf), dtype=np.float64)
                        cl.enqueue_copy(queue, c_rom, d_rom)
                        cl.enqueue_copy(queue, c_par, d_par)
                        cl.enqueue_copy(queue, c_tur, d_tur)
                        cl.enqueue_copy(queue, c_ker, d_ker).wait()
                        rom[sl] = c_rom
                        par_a[sl] = c_par
                        tur_a[sl] = c_tur
                        ker_a[sl] = c_ker
                        pos = end
                    except Exception as exc:
                        if _is_oom_error(exc):
                            if chunk > 1:
                                chunk = max(1, chunk // 2)
                                continue
                            warnings.warn(
                                f"OpenCL XRD grid OOM at chunk=1 ({exc}); falling back to CPU.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            done = False
                            break
                        if pref == "opencl":
                            raise
                        warnings.warn(
                            f"OpenCL XRD grid failed ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        done = False
                        break
                else:
                    par = par_a if (E1 > 0 and E2 > 0) else None
                    tur = tur_a if (K1 > 0 and K2 > 0) else None
                    ker = ker_a if role_mode != 0 else None
                    done = True
        except Exception as exc:
            if pref == "opencl" and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"OpenCL XRD grid failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            done = False

    if not done:
        used = GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
        a1_2 = a1[:, None]
        a2_2 = a2[:, None]
        f1_2 = f1[None, :]
        f2_2 = 1.0 - f1_2
        rom = f1_2 * a1_2 + f2_2 * a2_2
        par = (
            (f1_2 * E1 * a1_2 + f2_2 * E2 * a2_2) / (f1_2 * E1 + f2_2 * E2)
            if (E1 > 0 and E2 > 0)
            else None
        )
        tur = (
            (f1_2 * K1 * a1_2 + f2_2 * K2 * a2_2) / (f1_2 * K1 + f2_2 * K2)
            if (K1 > 0 and K2 > 0)
            else None
        )
        if role_mode == 1:
            tm, ti = K1 / (3.0 * K1 + 4.0 * Gm), K2 / (3.0 * K2 + 4.0 * Gm)
            ker = (a1_2 * f1_2 * tm + a2_2 * f2_2 * ti) / (f1_2 * tm + f2_2 * ti)
        elif role_mode == 2:
            tm, ti = K2 / (3.0 * K2 + 4.0 * Gm), K1 / (3.0 * K1 + 4.0 * Gm)
            ker = (a2_2 * f2_2 * tm + a1_2 * f1_2 * ti) / (f2_2 * tm + f1_2 * ti)
        else:
            ker = None

    squeeze = (
        temperature_grid_C is None
        and peak_areas_1_batch is None
        and r_factors_1_batch is None
        and peak_areas_2_batch is None
        and r_factors_2_batch is None
    )
    if squeeze:
        rom = rom[0]
        par = None if par is None else par[0]
        tur = None if tur is None else tur[0]
        ker = None if ker is None else ker[0]

    return {
        "f1": f1,
        "f2": f2,
        "alpha1_SI": a1[0] if squeeze else a1,
        "alpha2_SI": a2[0] if squeeze else a2,
        "rom_SI": rom,
        "parallel_SI": par,
        "turner_SI": tur,
        "kerner_SI": ker,
        "kerner_unavailable_reason": kerner_reason,
        "backend": used.backend,
        "device_name": used.device_name,
    }


# ---------------------------------------------------------------------------
# Batched GPU/CPU Monte Carlo uncertainty propagation for 2-phase XRD + CTE
# ---------------------------------------------------------------------------

def _draw_vector(
    rng: np.random.Generator,
    n: int,
    mean: float,
    sd: float | None,
    dist: str,
    lower: float | None = None,
    upper: float | None = None,
) -> np.ndarray:
    if sd is None or sd <= 0.0:
        return np.full(n, float(mean), dtype=np.float64)
    if dist == "normal":
        return rng.normal(float(mean), float(sd), size=n).astype(np.float64)
    a = -np.inf if lower is None else (float(lower) - float(mean)) / float(sd)
    b = np.inf if upper is None else (float(upper) - float(mean)) / float(sd)
    return np.asarray(
        stats.truncnorm.rvs(a, b, loc=float(mean), scale=float(sd), size=n, random_state=rng),
        dtype=np.float64,
    )


def _sample_phase_xrd_mc(
    rng: np.random.Generator,
    n: int,
    phase: PhaseInput,
    dist: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (alpha_SI (n,), valid_mask (n,)) for one phase across n MC draws."""
    if phase.use_direct_scalar_cte:
        if phase.direct_alpha is None:
            return np.full(n, np.nan), np.zeros(n, dtype=bool)
        val = alpha_to_si(phase.direct_alpha, phase.direct_alpha_unit)
        return np.full(n, val, dtype=np.float64), np.ones(n, dtype=bool)

    enabled = [r for r in phase.plane_rows if r.enabled]
    if not enabled:
        return np.full(n, np.nan), np.zeros(n, dtype=bool)

    m_hkl = len(enabled)
    alphas_si = np.empty((n, m_hkl), dtype=np.float64)
    pa = np.empty((n, m_hkl), dtype=np.float64)
    rf = np.empty((n, m_hkl), dtype=np.float64)
    valid = np.ones(n, dtype=bool)

    for j, row in enumerate(enabled):
        a_draw = _draw_vector(rng, n, row.alpha_hkl, row.alpha_standard_deviation, dist)
        alphas_si[:, j] = a_draw * (alpha_to_si(1.0, row.alpha_unit))
        p_draw = _draw_vector(rng, n, row.peak_area, row.peak_area_standard_deviation, dist, lower=0.0)
        r_draw = _draw_vector(rng, n, row.R_factor, row.R_factor_standard_deviation, dist, lower=1e-12)
        pa[:, j] = p_draw
        rf[:, j] = r_draw
        valid &= p_draw >= 0.0
        if phase.r_factor_definition != RFactorDefinition.CUSTOM_WEIGHT:
            valid &= r_draw > 0.0

    defn = phase.r_factor_definition
    if defn == RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY:
        ci = np.where(rf > 0.0, pa / np.where(rf > 0.0, rf, 1.0), -1.0)
    elif defn == RFactorDefinition.MULTIPLICATIVE_CORRECTION:
        ci = pa * rf
    elif defn == RFactorDefinition.ALREADY_CORRECTED_WEIGHT:
        ci = pa
    elif defn == RFactorDefinition.CUSTOM_WEIGHT:
        cw = np.array(
            [-1.0 if r.custom_weight is None else float(r.custom_weight) for r in enabled],
            dtype=np.float64,
        )
        if np.any(cw < 0.0):
            return np.full(n, np.nan), np.zeros(n, dtype=bool)
        ci = np.broadcast_to(cw[None, :], (n, m_hkl))
    else:
        return np.full(n, np.nan), np.zeros(n, dtype=bool)

    valid &= np.all(ci >= 0.0, axis=1)
    tot = np.sum(ci, axis=1)
    valid &= tot > 0.0
    safe_tot = np.where(tot > 0.0, tot, 1.0)
    alpha_mean = np.sum(ci * alphas_si, axis=1) / safe_tot
    return alpha_mean, valid


def _sample_phase_elastic_mc(
    rng: np.random.Generator,
    n: int,
    phase: PhaseInput,
    dist: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return SI (E, nu, K, G, valid_mask) arrays of length n."""
    scale = modulus_to_si(1.0, phase.modulus_unit)
    valid = np.ones(n, dtype=bool)

    if phase.Young_modulus_E is not None:
        E_raw = _draw_vector(rng, n, phase.Young_modulus_E, phase.E_sd, dist, lower=1e-12)
        valid &= E_raw > 0.0
        E = E_raw * scale
    else:
        E = np.full(n, np.nan, dtype=np.float64)

    if phase.Poisson_ratio_nu is not None:
        nu = _draw_vector(rng, n, phase.Poisson_ratio_nu, phase.nu_sd, dist, lower=-0.999, upper=0.499)
        valid &= (nu > -1.0) & (nu < 0.5) & (np.abs(1.0 - 2.0 * nu) >= 1e-15)
    else:
        nu = np.full(n, np.nan, dtype=np.float64)

    if phase.bulk_modulus_K is not None:
        K_raw = _draw_vector(rng, n, phase.bulk_modulus_K, phase.K_sd, dist, lower=1e-12)
        valid &= K_raw > 0.0
        K_in = K_raw * scale
    else:
        K_in = None

    if phase.shear_modulus_G is not None:
        G_raw = _draw_vector(rng, n, phase.shear_modulus_G, phase.G_sd, dist, lower=1e-12)
        valid &= G_raw > 0.0
        G_in = G_raw * scale
    else:
        G_in = None

    has_enu = (phase.Young_modulus_E is not None) and (phase.Poisson_ratio_nu is not None)
    has_kg = (K_in is not None) and (G_in is not None)

    if has_enu:
        safe_nu = np.where(valid, nu, 0.25)
        K = E / (3.0 * (1.0 - 2.0 * safe_nu))
        G = E / (2.0 * (1.0 + safe_nu))
        valid &= (K > 0.0) & (G > 0.0)
    elif has_kg:
        K = K_in  # type: ignore[assignment]
        G = G_in  # type: ignore[assignment]
    else:
        K = K_in if K_in is not None else np.full(n, np.nan, dtype=np.float64)
        G = G_in if G_in is not None else np.full(n, np.nan, dtype=np.float64)

    return E, nu, K, G, valid


def evaluate_monte_carlo_gpu(
    phase1: PhaseInput,
    phase2: PhaseInput,
    settings: ProjectSettings,
    *,
    model: ModelName = ModelName.ROM,
    n_samples: int | None = None,
    seed: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Batched float64 GPU/CPU Monte Carlo evaluation matching cte_app.uncertainty.run_monte_carlo."""
    pref = resolve_device_preference(device)
    n = int(n_samples if n_samples is not None else settings.mc_n_samples)
    if n <= 0:
        raise ValueError("n_samples must be a positive integer.")
    seed_val = settings.mc_seed if seed is None else seed
    rng = np.random.default_rng(seed_val)
    dist = settings.mc_distribution

    f1_raw = _draw_vector(rng, n, phase1.volume_fraction, phase1.volume_fraction_sd, dist, 0.0, 1.0)
    f2_raw = _draw_vector(rng, n, phase2.volume_fraction, phase2.volume_fraction_sd, dist, 0.0, 1.0)
    f_sum = f1_raw + f2_raw
    valid = (f1_raw >= 0.0) & (f2_raw >= 0.0) & (f_sum > 0.0)
    safe_sum = np.where(f_sum > 0.0, f_sum, 1.0)
    f1 = f1_raw / safe_sum
    f2 = f2_raw / safe_sum

    a1, v_a1 = _sample_phase_xrd_mc(rng, n, phase1, dist)
    a2, v_a2 = _sample_phase_xrd_mc(rng, n, phase2, dist)
    E1, nu1, K1, G1, v_e1 = _sample_phase_elastic_mc(rng, n, phase1, dist)
    E2, nu2, K2, G2, v_e2 = _sample_phase_elastic_mc(rng, n, phase2, dist)
    valid &= v_a1 & v_a2 & v_e1 & v_e2

    if model == ModelName.PARALLEL:
        valid &= np.isfinite(E1) & np.isfinite(E2) & (E1 > 0.0) & (E2 > 0.0)
    elif model == ModelName.TURNER:
        valid &= np.isfinite(K1) & np.isfinite(K2) & (K1 > 0.0) & (K2 > 0.0)
    elif model == ModelName.KERNER:
        if phase1.role == PhaseRole.MATRIX and phase2.role == PhaseRole.INCLUSION:
            valid &= np.isfinite(K1) & np.isfinite(K2) & np.isfinite(G1) & (K1 > 0) & (K2 > 0) & (G1 > 0)
        elif phase2.role == PhaseRole.MATRIX and phase1.role == PhaseRole.INCLUSION:
            valid &= np.isfinite(K1) & np.isfinite(K2) & np.isfinite(G2) & (K1 > 0) & (K2 > 0) & (G2 > 0)
        else:
            valid[:] = False
    elif model != ModelName.ROM:
        valid[:] = False

    idx = np.where(valid)[0]
    rejected = int(n - idx.size)
    info = get_gpu_backend(device, require_fp64=True)
    if idx.size == 0:
        return {
            "samples": np.array([], dtype=np.float64),
            "param_matrix": np.empty((0, 11), dtype=np.float64),
            "rejected": rejected,
            "n_total": n,
            "backend": "cpu",
        }

    a1_v, a2_v = a1[idx], a2[idx]
    f1_v, f2_v = f1[idx], f2[idx]
    E1_v, E2_v = E1[idx], E2[idx]
    K1_v, K2_v = K1[idx], K2[idx]
    G1_v, G2_v = G1[idx], G2[idx]

    use_gpu = info.backend == "cupy" and (idx.size >= 128 or pref == "cupy")
    used_gpu = False
    samples: np.ndarray | None = None
    if use_gpu:
        n_valid = int(idx.size)
        samples_buf = np.empty(n_valid, dtype=np.float64)
        chunk = max(1, min(n_valid, estimate_vram_batch_size(128, device=device)))
        pos = 0
        try:
            import cupy as cp

            while pos < n_valid:
                end = min(n_valid, pos + chunk)
                try:
                    ga1, ga2 = cp.asarray(a1_v[pos:end]), cp.asarray(a2_v[pos:end])
                    gf1, gf2 = cp.asarray(f1_v[pos:end]), cp.asarray(f2_v[pos:end])
                    if model == ModelName.ROM:
                        g_out = gf1 * ga1 + gf2 * ga2
                    elif model == ModelName.PARALLEL:
                        gE1, gE2 = cp.asarray(E1_v[pos:end]), cp.asarray(E2_v[pos:end])
                        g_out = (gf1 * gE1 * ga1 + gf2 * gE2 * ga2) / (gf1 * gE1 + gf2 * gE2)
                    elif model == ModelName.TURNER:
                        gK1, gK2 = cp.asarray(K1_v[pos:end]), cp.asarray(K2_v[pos:end])
                        g_out = (gf1 * gK1 * ga1 + gf2 * gK2 * ga2) / (gf1 * gK1 + gf2 * gK2)
                    else:
                        gK1, gK2 = cp.asarray(K1_v[pos:end]), cp.asarray(K2_v[pos:end])
                        if phase1.role == PhaseRole.MATRIX:
                            gGm = cp.asarray(G1_v[pos:end])
                            tm = gK1 / (3.0 * gK1 + 4.0 * gGm)
                            ti = gK2 / (3.0 * gK2 + 4.0 * gGm)
                            g_out = (ga1 * gf1 * tm + ga2 * gf2 * ti) / (gf1 * tm + gf2 * ti)
                        else:
                            gGm = cp.asarray(G2_v[pos:end])
                            tm = gK2 / (3.0 * gK2 + 4.0 * gGm)
                            ti = gK1 / (3.0 * gK1 + 4.0 * gGm)
                            g_out = (ga2 * gf2 * tm + ga1 * gf1 * ti) / (gf2 * tm + gf1 * ti)
                    samples_buf[pos:end] = cp.asnumpy(g_out)
                    pos = end
                except Exception as exc:
                    if _is_oom_error(exc):
                        _free_cupy_pool(cp)
                        if chunk > 1:
                            chunk = max(1, chunk // 2)
                            continue
                        warnings.warn(
                            f"CuPy Monte Carlo OOM at chunk=1 ({exc}); falling back to CPU.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        samples_buf = None
                        break
                    if pref == "cupy":
                        raise
                    warnings.warn(
                        f"CuPy Monte Carlo failed ({exc}); falling back to CPU.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    samples_buf = None
                    break
            if samples_buf is not None:
                samples = samples_buf
                used_gpu = True
        except Exception as exc:
            if pref == "cupy" and not _is_oom_error(exc):
                raise
            warnings.warn(
                f"CuPy Monte Carlo failed ({exc}); falling back to CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            samples = None

    if samples is None:
        if model == ModelName.ROM:
            samples = f1_v * a1_v + f2_v * a2_v
        elif model == ModelName.PARALLEL:
            samples = (f1_v * E1_v * a1_v + f2_v * E2_v * a2_v) / (f1_v * E1_v + f2_v * E2_v)
        elif model == ModelName.TURNER:
            samples = (f1_v * K1_v * a1_v + f2_v * K2_v * a2_v) / (f1_v * K1_v + f2_v * K2_v)
        else:
            if phase1.role == PhaseRole.MATRIX:
                tm = K1_v / (3.0 * K1_v + 4.0 * G1_v)
                ti = K2_v / (3.0 * K2_v + 4.0 * G1_v)
                samples = (a1_v * f1_v * tm + a2_v * f2_v * ti) / (f1_v * tm + f2_v * ti)
            else:
                tm = K2_v / (3.0 * K2_v + 4.0 * G2_v)
                ti = K1_v / (3.0 * K1_v + 4.0 * G2_v)
                samples = (a2_v * f2_v * tm + a1_v * f1_v * ti) / (f2_v * tm + f1_v * ti)

    P = np.column_stack((a1_v, a2_v, f1_v, E1_v, E2_v, nu1[idx], nu2[idx], K1_v, K2_v, G1_v, G2_v))
    return {
        "samples": samples,
        "param_matrix": P,
        "rejected": rejected,
        "n_total": n,
        "backend": info.backend if used_gpu else "cpu",
    }
