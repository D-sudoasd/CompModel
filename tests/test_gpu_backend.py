"""Tests for default-on discrete RTX GPU acceleration in cte_app."""

from __future__ import annotations

import json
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
    for ra, rc in zip(rows_auto, rows_cpu):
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
