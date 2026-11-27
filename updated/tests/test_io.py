import json
import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat

from rgbd_reference.geometry import backproject
from rgbd_reference.io import RGBDFrame, load_npz, load_mat_frame, save_result
from rgbd_reference.solver import refine


def frame():
    return RGBDFrame(np.ones((6, 8)), np.full((6, 8, 3), .5),
                     np.array([[20., 2., 3.], [0, 25., 2.], [0, 0, 1.]]), depth_unit="m")


def test_black_pixels_remain_valid_and_srgb_is_linearized():
    original = frame(); original.rgb[0, 0] = 0
    f = RGBDFrame(original.depth, original.rgb, original.K)
    assert f.mask[0, 0] and f.intensity[0, 0] == 0
    assert f.intensity[1, 1] == pytest.approx(((.5+.055)/1.055)**2.4)
    linear = RGBDFrame(original.depth, original.rgb, original.K, color_space="linear")
    assert linear.intensity[1, 1] == pytest.approx(.5)


def test_invalid_depth_is_masked_without_erasing_valid_black():
    f = frame(); f.depth[0, :4] = [0, -1, np.nan, np.inf]; f.rgb[1, 1] = 0
    f = RGBDFrame(f.depth, f.rgb, f.K)
    assert not f.mask[0, :4].any() and np.all(f.depth[0, :4] == 0)
    assert f.mask[1, 1]


def test_explicit_subsampling_preserves_camera_points_with_skew():
    f = frame(); small = f.subsample(2)
    np.testing.assert_allclose(backproject(small.depth, small.K), backproject(f.depth, f.K)[::2, ::2])


def test_mat_roundtrip_scaling_and_principal_point_conversion(tmp_path):
    f = frame(); K_one = f.K.copy(); K_one[:2, 2] += 1
    savemat(tmp_path/"depth.mat", {"z_im": f.depth*1000})
    savemat(tmp_path/"K.mat", {"K": K_one})
    mask = f.mask.copy(); mask[0, 0] = False
    savemat(tmp_path/"mask.mat", {"mask": mask})
    Image.fromarray(np.full((6, 8, 3), 128, np.uint8)).save(tmp_path/"color.tif")
    loaded = load_mat_frame(tmp_path/"depth.mat", tmp_path/"color.tif", tmp_path/"K.mat",
                            tmp_path/"mask.mat", depth_scale=.001, principal_point_origin="one", depth_unit="m")
    np.testing.assert_allclose(loaded.K, f.K)
    np.testing.assert_allclose(loaded.depth[mask], 1)
    assert loaded.depth[0, 0] == 0 and loaded.depth_unit == "m"


def test_npz_output_is_nonpickled_and_ply_vertex_count_matches(tmp_path):
    f = frame(); f.mask[0, 0] = False; f.depth[0, 0] = 0
    result = refine(f, method="bilateral"); save_result(tmp_path, f, result)
    with np.load(tmp_path/"result.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["mask"], f.mask)
        np.testing.assert_allclose(arrays["depth_refined"][f.mask], 1)
        assert str(arrays["depth_unit"]) == "m"
    text = (tmp_path/"refined.ply").read_text()
    assert f"element vertex {f.mask.sum()}\n" in text
    assert len(text.split("end_header\n")[1].strip().splitlines()) == f.mask.sum()
    assert "nan" not in text.lower()
    metrics = json.loads((tmp_path/"metrics.json").read_text())
    assert metrics["paper_reproduction"] is False


def test_npz_missing_and_pickled_metadata_rejected(tmp_path):
    f = frame()
    np.savez(tmp_path/"missing.npz", depth=f.depth)
    with pytest.raises(ValueError, match="missing"):
        load_npz(tmp_path/"missing.npz")
    np.savez(tmp_path/"unsafe.npz", depth=f.depth, rgb=f.rgb, K=f.K, color_space=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        load_npz(tmp_path/"unsafe.npz")


@pytest.mark.parametrize("change", ["unaligned", "range", "mask", "intrinsics"])
def test_rejects_invalid_inputs(change):
    f = frame()
    if change == "unaligned": f.rgb = f.rgb[:-1]
    elif change == "range": f.rgb[0, 0, 0] = 1.1
    elif change == "mask": f.mask = np.full(f.mask.shape, np.nan)
    elif change == "intrinsics": f.K[0, 0] = 0
    with pytest.raises(ValueError):
        RGBDFrame(f.depth, f.rgb, f.K, f.mask)
