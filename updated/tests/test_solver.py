import numpy as np
import pytest
from rgbd_reference.io import RGBDFrame
from rgbd_reference.solver import RefinementConfig, refine
from rgbd_reference.synthetic import fixture, error_metrics


@pytest.mark.parametrize("seed", [0, 7, 23])
def test_known_lighting_refinement_improves_own_analytic_fixture(seed):
    frame, truth, lighting = fixture(seed=seed)
    result = refine(frame, lighting=lighting)
    metrics = result["metrics"]
    assert metrics["objective_final"] < .2*metrics["objective_initial"]
    initial = error_metrics(frame.depth, truth, frame.mask)["rmse"]
    baseline = error_metrics(result["depth_bilateral"], truth, frame.mask)["rmse"]
    refined = error_metrics(result["depth_refined"], truth, frame.mask)["rmse"]
    assert refined < baseline < initial
    assert np.all(result["depth_refined"][~frame.mask] == 0)
    assert np.all(np.isfinite(result["depth_refined"][frame.mask]))
    ratio = result["depth_refined"][frame.mask]/frame.depth[frame.mask]
    assert np.all((ratio >= .8) & (ratio <= 1.2))
    assert metrics["lighting_source"] == "supplied" and not metrics["paper_reproduction"]


def test_depth_unit_rescaling_preserves_solution():
    frame, _, lighting = fixture(width=24, height=20)
    metric = refine(frame, lighting=lighting)
    millimeter = RGBDFrame(frame.depth*1000, frame.rgb, frame.K, frame.mask, "linear", "mm")
    scaled = refine(millimeter, lighting=lighting)
    np.testing.assert_allclose(scaled["depth_refined"]/1000, metric["depth_refined"], atol=2e-7)
    assert scaled["metrics"]["depth_unit"] == "mm"


def test_evaluation_budget_is_reported_as_unconverged():
    frame, _, lighting = fixture(width=24, height=20)
    result = refine(frame, RefinementConfig(max_nfev=1), lighting=lighting)
    assert result["metrics"]["optimizer_success"] is False
    assert result["metrics"]["optimizer_status"] == 0
    assert result["metrics"]["nfev"] == 1


def test_piecewise_material_iteration_limit_is_separate_from_depth_status():
    frame, _, lighting = fixture(width=24, height=20)
    result = refine(frame, RefinementConfig(material_maxiter=1, max_nfev=2), method="piecewise", lighting=lighting)
    metrics = result["metrics"]; fits = metrics["material_fit"]
    assert metrics["material_fit_success"] is False
    assert fits["albedo_lsqr_stop"] == 7 and fits["albedo_lsqr_iterations"] == 1
    assert fits["albedo_residual_norm"] > 0 and fits["albedo_normal_residual_norm"] > 0
    assert any("material LSQR" in line for line in metrics["limits"])


def test_piecewise_known_plane_recovers_two_constant_albedos_without_edge_blur():
    h, w = 12, 16
    depth = np.ones((h, w)); rgb = np.full((h, w, 3), .3); rgb[:, w//2:] = .6
    frame = RGBDFrame(depth, rgb, np.array([[30., 0, 7.5], [0, 30., 5.5], [0, 0, 1.]]), color_space="linear")
    result = refine(frame, method="piecewise", lighting=[0, 0, -.5, 0])
    np.testing.assert_allclose(result["albedo"][:, :w//2], .6, atol=1e-6)
    np.testing.assert_allclose(result["albedo"][:, w//2:], 1.2, atol=1e-6)
    assert result["metrics"]["material_fit_success"] is True
    np.testing.assert_allclose(result["depth_refined"], 1, atol=1e-8)


def test_estimated_lighting_flat_plane_reports_nonidentifiability():
    frame = RGBDFrame(np.ones((8, 8)), np.full((8, 8, 3), .5), np.eye(3), color_space="linear")
    result = refine(frame)
    assert result["metrics"]["lighting_design_rank"] < 4
    assert any("rank-deficient" in line for line in result["metrics"]["limits"])


def test_pixel_guard_runs_before_sparse_geometry(monkeypatch):
    frame, _, _ = fixture()
    def must_not_build(_):
        raise AssertionError("large input should be rejected before geometry allocation")
    monkeypatch.setattr("rgbd_reference.solver.Domain.build", must_not_build)
    with pytest.raises(ValueError, match="subsample"):
        refine(frame, RefinementConfig(max_pixels=10))
