import numpy as np
import pytest

from rgbd_reference.geometry import Domain, backproject, camera_rays, normals_from_depth
from rgbd_reference.solver import bilateral_depth


def test_zero_based_projection_with_skew_and_principal_point():
    K = np.array([[120., 7., 3.], [0, 100., 2.], [0, 0, 1.]])
    depth = np.full((5, 7), 2.4)
    xyz = backproject(depth, K)
    assert np.allclose(xyz[2, 3], [0, 0, 2.4])
    pixels = xyz @ K.T
    pixels /= pixels[..., 2, None]
    v, u = np.indices(depth.shape)
    np.testing.assert_allclose(pixels[..., 0], u, atol=1e-13)
    np.testing.assert_allclose(pixels[..., 1], v, atol=1e-13)
    # Subtracting a second pixel would fail this independent projection test.
    np.testing.assert_allclose(xyz[2, 4], [2.4/120, 0, 2.4])


def test_perspective_slanted_plane_normals_and_holes():
    K = np.array([[50., 3., 6.], [0, 60., 5.], [0, 0, 1.]])
    rays = camera_rays((11, 13), K)
    # Plane a*x+b*y+c*z=d, with an analytic normal facing the camera.
    n = np.array([.2, -.3, -1.]); n /= np.linalg.norm(n)
    depth = -2 / (rays @ n)
    mask = np.ones(depth.shape, bool); mask[4:7, 5:8] = False
    normals, good = normals_from_depth(depth, K, mask)
    np.testing.assert_allclose(normals[good], np.broadcast_to(n, normals[good].shape), atol=2e-14)
    assert not good[~mask].any()
    assert np.isnan(normals[~mask]).all()
    domain = Domain.build(mask)
    assert np.max(np.abs(domain.laplacian @ np.ones(mask.sum()))) < 1e-14


def test_disconnected_regions_do_not_cross_invalid_pixels():
    depth = np.full((5, 7), 2.); depth[:, 4:] = 8.
    mask = np.ones(depth.shape, bool); mask[:, 3] = False
    smoothed = bilateral_depth(depth, mask, radius=1, sigma_range=100)
    np.testing.assert_allclose(smoothed[:, :3], 2)
    np.testing.assert_allclose(smoothed[:, 4:], 8)
    assert np.all(smoothed[:, 3] == 0)
    normals, good = normals_from_depth(depth, np.eye(3), mask)
    np.testing.assert_allclose(normals[good], np.broadcast_to([0, 0, -1], normals[good].shape), atol=1e-14)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, 2, .25])
@pytest.mark.parametrize("operation", ["backproject", "normals", "domain", "bilateral"])
def test_public_geometry_rejects_nonbinary_masks(value, operation):
    depth = np.ones((4, 5)); mask = np.ones_like(depth); mask[0, 0] = value
    with pytest.raises(ValueError, match="binary"):
        if operation == "backproject":
            backproject(depth, np.eye(3), mask)
        elif operation == "normals":
            normals_from_depth(depth, np.eye(3), mask)
        elif operation == "domain":
            Domain.build(mask)
        else:
            bilateral_depth(depth, mask)


@pytest.mark.parametrize("value", [np.nan, np.inf, 0, -1])
def test_bilateral_rejects_invalid_sigmas(value):
    with pytest.raises(ValueError):
        bilateral_depth(np.ones((3, 3)), np.ones((3, 3), bool), sigma_range=value)


def test_bilateral_reduces_noise_without_filling_holes():
    rng = np.random.default_rng(9)
    depth = 2 + rng.normal(0, .02, (40, 50))
    mask = np.ones(depth.shape, bool); mask[17:20, 20:24] = False
    depth[~mask] = np.nan
    output = bilateral_depth(depth, mask, sigma_range=.1)
    assert np.sqrt(np.mean((output[mask]-2)**2)) < .5*np.sqrt(np.mean((depth[mask]-2)**2))
    assert np.all(output[~mask] == 0)
