"""Tests for default-on discrete RTX GPU acceleration in cte_app."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cte_app.batch import main as batch_main
from cte_app.composite_models import (
    CompositeModelError,
    model_kerner,
    model_parallel,
    model_rom,
    model_turner,
    resolve_elastic_properties,
)
from cte_app.composite_project import demo_project, sweep
from cte_app.gpu_backend import (
    device_context,
    estimate_vram_batch_size,
    evaluate_homogenization_sweep_gpu,
    evaluate_xrd_cte_grid_gpu,
    get_gpu_backend,
    resolve_device_preference,
    score_opencl_device,
    select_opencl_device,
)
from cte_app.homogenization import Composite, Constituent, HomogenizationError, evaluate
from cte_app.phase_weighting import compute_phase_xrd_cte
from cte_app.schemas import (
    ModelName,
    PhaseInput,
    PhaseRole,
    PlaneFamilyRow,
    ProjectSettings,
    RFactorDefinition,
    TemperaturePoint,
)
from cte_app.uncertainty import run_monte_carlo


def test_opencl_ranking_prefers_discrete_rtx_over_36gb_gfx1036_igpu():
    amd_plat = SimpleNamespace(name="AMD Accelerated Parallel Processing")
    amd_igpu = SimpleNamespace(
        name="gfx1036",
        vendor_id=0x1002,
        host_unified_memory=True,
        max_compute_units=1,
        global_mem_size=int(36.03 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    nv_plat = SimpleNamespace(name="NVIDIA CUDA")
    rtx_gpu = SimpleNamespace(
        name="NVIDIA GeForce RTX 5060 Ti",
        vendor_id=0x10DE,
        host_unified_memory=False,
        max_compute_units=36,
        global_mem_size=int(15.90 * 1024**3),
        double_fp_config=63,
        extensions="cl_khr_fp64",
    )
    assert score_opencl_device(nv_plat, rtx_gpu) > score_opencl_device(amd_plat, amd_igpu)

    fake_platforms = [
        SimpleNamespace(
            name="AMD Accelerated Parallel Processing",
            get_devices=lambda *a, **k: [amd_igpu],
        ),
        SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda *a, **k: [rtx_gpu]),
    ]
    sel = select_opencl_device(platforms=fake_platforms, require_fp64=True)
    assert sel is not None
    assert (sel[0], sel[1]) == (1, 0)
    assert "RTX" in sel[2].device_name
    assert not sel[2].host_unified_memory


def test_default_on_gpu_and_cpu_fallback_controls(monkeypatch, capsys):
    monkeypatch.delenv("COMPCTE_DEVICE", raising=False)
    monkeypatch.delenv("COMPMODEL_DEVICE", raising=False)
    monkeypatch.delenv("SYNRAD_GPU", raising=False)

    assert resolve_device_preference() == "auto"
    info = get_gpu_backend()
    if info.backend != "cpu":
        assert "gfx1036" not in info.device_name.lower()
        assert not info.host_unified_memory
        assert info.supports_fp64

    with device_context("cpu"):
        assert get_gpu_backend().backend == "cpu"

    monkeypatch.setenv("SYNRAD_GPU", "0")
    assert get_gpu_backend().backend == "cpu"
    assert estimate_vram_batch_size(256) >= 1024

    assert batch_main(["--check-backend", "--no-gpu"]) == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["backend"] == "cpu"


@pytest.mark.parametrize("family", ["elastic", "alpha", "k", "sigma", "thermal", "custom"])
def test_multiphase_homogenization_sweep_gpu_matches_scalar_reference(family: str):
    proj = demo_project()
    rows_auto = sweep(proj, family, phase_index=0, points=101, xi=2.5, device="auto")
    rows_cpu = sweep(proj, family, phase_index=0, points=101, xi=2.5, device="cpu")
    assert len(rows_auto) == len(rows_cpu)
    for ra, rc in zip(rows_auto, rows_cpu, strict=True):
        assert ra["model"] == rc["model"]
        assert ra["property"] == rc["property"]
        assert ra["reason"] == rc["reason"]
        if rc["value_SI"] is None:
            assert ra["value_SI"] is None
        else:
            assert ra["value_SI"] == pytest.approx(rc["value_SI"], rel=1e-12, abs=1e-15)

    for backend_name in ("cupy", "opencl", "cpu"):
        b_info = get_gpu_backend(backend_name)
        if backend_name in {"cupy", "opencl"} and b_info.backend != backend_name:
            continue
        res = evaluate_homogenization_sweep_gpu(
            proj, family, phase_index=0, points=129, xi=2.5, device=backend_name
        )
        # Spot-check interior composition against scalar evaluate
        step = 37
        val = float(res["sweep_fractions"][step])
        check_p = demo_project()
        check_p.phases[0].fraction = val
        check_p.phases[1].fraction = 1.0 - val
        for est in evaluate(check_p, family, xi=2.5):
            if est.reason:
                assert est.model in res["unavailable_reasons"]
            else:
                for k, v in est.values.items():
                    assert res["models"][est.model][k][step] == pytest.approx(v, rel=1e-12, abs=1e-15)


def test_aspect_ratio_temperature_mass_basis_and_strict_kerner_guards():
    # 2D (composition x xi) Halpin-Tsai sweep
    proj = demo_project()
    xi_grid = np.linspace(0.5, 20.0, 16)
    res_xi = evaluate_homogenization_sweep_gpu(
        proj, "elastic", phase_index=1, points=128, xi=xi_grid, device="auto"
    )
    e_ht = res_xi["models"]["Halpin–Tsai"]["E"]
    assert e_ht.shape == (128, 16)
    assert np.all(np.diff(e_ht[64, :]) > 0.0)

    # Temperature x composition sweep + strict extrapolation guard
    tabs = [
        [TemperaturePoint(temperature_C=20.0, alpha=22.0), TemperaturePoint(temperature_C=200.0, alpha=25.0)],
        [TemperaturePoint(temperature_C=20.0, alpha=4.0), TemperaturePoint(temperature_C=200.0, alpha=5.0)],
    ]
    t_grid = np.linspace(20.0, 200.0, 32)
    res_t = evaluate_homogenization_sweep_gpu(
        proj,
        "alpha",
        phase_index=0,
        points=64,
        temperature_grid_C=t_grid,
        phase_alpha_tables=tabs,
        allow_temperature_extrapolation=False,
        device="auto",
    )
    assert res_t["models"]["Kerner"]["alpha"].shape == (32, 64)

    with pytest.raises(ValueError):
        evaluate_homogenization_sweep_gpu(
            proj,
            "alpha",
            phase_index=0,
            points=64,
            temperature_grid_C=np.array([10.0, 100.0]),
            phase_alpha_tables=tabs,
            allow_temperature_extrapolation=False,
        )

    # Missing matrix/inclusion MUST NOT silently compute Kerner or Mori-Tanaka
    no_role = Composite(
        [
            Constituent("A", 0.6, {"E": 70e9, "nu": 0.3, "alpha": 22e-6}, "unspecified"),
            Constituent("B", 0.4, {"E": 300e9, "nu": 0.2, "alpha": 5e-6}, "unspecified"),
        ]
    )
    res_nr = evaluate_homogenization_sweep_gpu(no_role, "alpha", points=64, device="auto")
    assert "Kerner" not in res_nr["models"]
    assert "matrix" in res_nr["unavailable_reasons"]["Kerner"]

    # Fraction sum != 1 MUST raise HomogenizationError
    bad_f = np.array([[0.4, 0.4], [0.5, 0.5]])
    with pytest.raises(HomogenizationError):
        evaluate_homogenization_sweep_gpu(proj, "alpha", fraction_matrix=bad_f)


def test_xrd_r_factor_phase_fraction_grid_and_gpu_monte_carlo():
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
        ],
    )
    f1_grid = np.linspace(0.0, 1.0, 257)
    w1 = compute_phase_xrd_cte(p1)
    w2 = compute_phase_xrd_cte(p2)
    e1 = resolve_elastic_properties(p1)
    e2 = resolve_elastic_properties(p2)

    for backend_name in ("auto", "cupy", "opencl", "cpu"):
        b_info = get_gpu_backend(backend_name)
        if backend_name in {"cupy", "opencl"} and b_info.backend != backend_name:
            continue
        grid = evaluate_xrd_cte_grid_gpu(p1, p2, f1_grid=f1_grid, device=backend_name)
        assert grid["alpha1_SI"] == pytest.approx(w1.alpha_phase_xrd_SI, rel=1e-13)
        assert grid["alpha2_SI"] == pytest.approx(w2.alpha_phase_xrd_SI, rel=1e-13)
        idx = 100
        vf1 = float(f1_grid[idx])
        vf2 = 1.0 - vf1
        assert grid["rom_SI"][idx] == pytest.approx(
            model_rom(w1.alpha_phase_xrd_SI, w2.alpha_phase_xrd_SI, vf1, vf2), rel=1e-13
        )
        assert grid["parallel_SI"][idx] == pytest.approx(
            model_parallel(w1.alpha_phase_xrd_SI, w2.alpha_phase_xrd_SI, vf1, vf2, e1.E, e2.E),
            rel=1e-13,
        )
        assert grid["turner_SI"][idx] == pytest.approx(
            model_turner(w1.alpha_phase_xrd_SI, w2.alpha_phase_xrd_SI, vf1, vf2, e1.K, e2.K),
            rel=1e-13,
        )
        assert grid["kerner_SI"][idx] == pytest.approx(
            model_kerner(w1.alpha_phase_xrd_SI, w2.alpha_phase_xrd_SI, vf1, vf2, e1.K, e2.K, e1.G),
            rel=1e-13,
        )

    # Unspecified roles MUST NOT return Kerner values
    p1_unspec = p1.model_copy(update={"role": PhaseRole.UNSPECIFIED})
    grid_unspec = evaluate_xrd_cte_grid_gpu(p1_unspec, p2, f1_grid=f1_grid, device="auto")
    assert grid_unspec["kerner_SI"] is None
    assert grid_unspec["kerner_unavailable_reason"] is not None

    # Sum != 1 MUST raise CompositeModelError
    with pytest.raises(CompositeModelError):
        evaluate_xrd_cte_grid_gpu(p1, p2, f1_grid=[0.5, 0.6], f2_grid=[0.6, 0.5])

    # GPU vs CPU Monte Carlo equivalence
    p1.volume_fraction_sd = 0.02
    p2.volume_fraction_sd = 0.02
    p1.plane_rows[0].alpha_standard_deviation = 0.3
    settings = ProjectSettings(mc_n_samples=1024, mc_seed=77, mc_distribution="truncated_normal")
    mc_gpu = run_monte_carlo(p1, p2, settings, model=ModelName.KERNER, device="auto")
    mc_cpu = run_monte_carlo(p1, p2, settings, model=ModelName.KERNER, device="cpu")
    assert mc_gpu.n_accepted == mc_cpu.n_accepted == 1024
    assert np.allclose(mc_gpu.samples, mc_cpu.samples, rtol=1e-13, atol=1e-16)


def test_edge_cases_empty_nan_invalid_fractions_kerner_and_cpu_only_opencl(monkeypatch):
    proj = demo_project()

    # Empty, NaN, inf, negative, and sum != 1 fraction matrices MUST raise ValueError (HomogenizationError)
    for bad_f in (
        np.empty((0, 2), dtype=np.float64),
        np.array([[np.nan, 0.5]]),
        np.array([[np.inf, 0.0]]),
        np.array([[-0.1, 1.1]]),
        np.array([[0.3, 0.3]]),
        np.array([[0.6, 0.6]]),
    ):
        for dev in ("auto", "cupy", "opencl", "cpu"):
            with pytest.raises(ValueError):
                evaluate_homogenization_sweep_gpu(proj, "elastic", fraction_matrix=bad_f, device=dev)

    # Empty xi array MUST mark Halpin-Tsai unavailable rather than succeeding silently
    res_empty_xi = evaluate_homogenization_sweep_gpu(proj, "elastic", points=16, xi=[], device="auto")
    assert "Halpin–Tsai" not in res_empty_xi["models"]
    assert "Halpin–Tsai" in res_empty_xi["unavailable_reasons"]

    # Non-contiguous & read-only fraction views + 1-row batch match CPU on all backends
    raw_f = np.column_stack((np.linspace(0.0, 1.0, 32), 1.0 - np.linspace(0.0, 1.0, 32)))[::-2]
    raw_f.setflags(write=False)
    ref_cpu = evaluate_homogenization_sweep_gpu(proj, "elastic", fraction_matrix=raw_f, device="cpu")
    for dev in ("cupy", "opencl"):
        if get_gpu_backend(dev).backend == dev:
            got = evaluate_homogenization_sweep_gpu(proj, "elastic", fraction_matrix=raw_f, device=dev)
            assert np.allclose(got["models"]["Hill"]["E"], ref_cpu["models"]["Hill"]["E"], rtol=1e-12, atol=1e-12)
            single = evaluate_homogenization_sweep_gpu(
                proj, "elastic", fraction_matrix=np.array([[0.25, 0.75]]), device=dev
            )
            single_cpu = evaluate_homogenization_sweep_gpu(
                proj, "elastic", fraction_matrix=np.array([[0.25, 0.75]]), device="cpu"
            )
            assert np.allclose(
                single["models"]["Hashin–Shtrikman lower"]["K"],
                single_cpu["models"]["Hashin–Shtrikman lower"]["K"],
                rtol=1e-12,
            )

    # XRD grid edge cases: empty f1_grid, NaN f1_grid, sum != 1, NaN peak areas, empty T grid, missing Kerner roles
    p1 = PhaseInput(
        phase_name="A",
        role=PhaseRole.MATRIX,
        volume_fraction=0.5,
        Young_modulus_E=70.0,
        Poisson_ratio_nu=0.33,
        use_direct_scalar_cte=True,
        direct_alpha=22.0,
    )
    p2 = PhaseInput(
        phase_name="B",
        role=PhaseRole.INCLUSION,
        volume_fraction=0.5,
        Young_modulus_E=300.0,
        Poisson_ratio_nu=0.22,
        use_direct_scalar_cte=True,
        direct_alpha=5.0,
    )
    for bad_grid_kwargs in (
        {"f1_grid": []},
        {"f1_grid": [np.nan, 0.5]},
        {"f1_grid": [-0.1, 0.5]},
        {"f1_grid": [0.3, 0.4], "f2_grid": [0.3, 0.4]},
        {"f1_grid": [0.5], "temperature_grid_C": []},
    ):
        with pytest.raises(ValueError):
            evaluate_xrd_cte_grid_gpu(p1, p2, **bad_grid_kwargs, device="auto")

    # Non-finite peak_areas_batch MUST raise ValueError (not silently produce NaN)
    p1_xrd = PhaseInput(
        phase_name="A_xrd",
        role=PhaseRole.MATRIX,
        volume_fraction=0.5,
        Young_modulus_E=70.0,
        Poisson_ratio_nu=0.33,
        r_factor_definition=RFactorDefinition.THEORETICAL_RELATIVE_INTENSITY,
        plane_rows=[PlaneFamilyRow(h=1, k=1, l=0, alpha_hkl=10.0, peak_area=50.0, R_factor=2.0)],
    )
    with pytest.raises(ValueError):
        evaluate_xrd_cte_grid_gpu(
            p1_xrd, p2, f1_grid=[0.5], peak_areas_1_batch=np.array([[np.nan]]), device="auto"
        )
    with pytest.raises(ValueError):
        evaluate_xrd_cte_grid_gpu(
            p1_xrd, p2, f1_grid=[0.5], peak_areas_1_batch=np.empty((0, 1)), device="auto"
        )

    # Non-positive Monte Carlo n_samples MUST raise ValueError (not ZeroDivisionError or swallowed)
    with pytest.raises(ValueError):
        run_monte_carlo(p1, p2, ProjectSettings(mc_n_samples=100, mc_seed=1), n_samples=0, device="auto")

    # Missing matrix/inclusion in MC Kerner rejects all draws cleanly without computing Kerner
    p1_no_role = p1.model_copy(update={"role": PhaseRole.UNSPECIFIED})
    mc_bad_role = run_monte_carlo(
        p1_no_role, p2, ProjectSettings(mc_n_samples=64, mc_seed=1), model=ModelName.KERNER, device="auto"
    )
    assert mc_bad_role.n_accepted == 0
    assert mc_bad_role.rejected_fraction == 1.0

    # CPU-only OpenCL platform is rejected
    class _CPUOnlyPlatform:
        name = "CPU OpenCL Runtime"

        def get_devices(self, device_type=None):
            if device_type is not None:
                raise RuntimeError("No GPU")
            return [
                SimpleNamespace(
                    name="CPU",
                    vendor_id=0x1022,
                    host_unified_memory=True,
                    max_compute_units=32,
                    global_mem_size=64 * 1024**3,
                    double_fp_config=63,
                    extensions="cl_khr_fp64",
                )
            ]

    monkeypatch.setitem(
        sys.modules,
        "pyopencl",
        SimpleNamespace(get_platforms=lambda: [_CPUOnlyPlatform()], device_type=SimpleNamespace(GPU=4)),
    )
    assert select_opencl_device(require_fp64=True) is None


def test_multithreaded_gpu_opencl_and_cupy_concurrency():
    proj = demo_project()
    p1 = PhaseInput(
        phase_name="A",
        role=PhaseRole.MATRIX,
        volume_fraction=0.6,
        Young_modulus_E=70.0,
        Poisson_ratio_nu=0.33,
        use_direct_scalar_cte=True,
        direct_alpha=22.0,
    )
    p2 = PhaseInput(
        phase_name="B",
        role=PhaseRole.INCLUSION,
        volume_fraction=0.4,
        Young_modulus_E=300.0,
        Poisson_ratio_nu=0.22,
        use_direct_scalar_cte=True,
        direct_alpha=5.0,
    )
    f1_grid = np.linspace(0.0, 1.0, 257)
    ref_el = evaluate_homogenization_sweep_gpu(proj, "elastic", points=129, device="cpu")["models"]["Hill"]["E"]
    ref_ker = evaluate_xrd_cte_grid_gpu(p1, p2, f1_grid=f1_grid, device="cpu")["kerner_SI"]

    def _worker(args: tuple[int, str]) -> tuple[np.ndarray, np.ndarray]:
        idx, dev = args
        r1 = evaluate_homogenization_sweep_gpu(proj, "elastic", points=129, device=dev)["models"]["Hill"]["E"]
        r2 = evaluate_xrd_cte_grid_gpu(p1, p2, f1_grid=f1_grid, device=dev)["kerner_SI"]
        return r1, r2

    for dev in ("opencl", "cupy"):
        if get_gpu_backend(dev).backend != dev:
            continue
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, [(i, dev) for i in range(16)]))
        for r1, r2 in results:
            assert np.allclose(r1, ref_el, rtol=1e-12, atol=1e-12)
            assert np.allclose(r2, ref_ker, rtol=1e-13, atol=1e-15)
