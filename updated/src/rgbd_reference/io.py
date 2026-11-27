"""Validated aligned RGB-D loading and transparent numerical/point-cloud output."""

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.io import loadmat
from .geometry import validate_intrinsics, validate_mask, backproject


def _rgb_float(rgb):
    a = np.asarray(rgb)
    if a.dtype == np.uint8:
        a = a.astype(np.float64) / 255
    elif np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float64)
    else:
        raise ValueError("rgb must be uint8 or floating point in [0,1]")
    if a.ndim != 3 or a.shape[2] != 3 or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("rgb must be finite H x W x 3 with values in [0,1]")
    return a


@dataclass
class RGBDFrame:
    depth: np.ndarray
    rgb: np.ndarray
    K: np.ndarray
    mask: np.ndarray | None = None
    color_space: str = "srgb"
    depth_unit: str = "unspecified input units"

    def __post_init__(self):
        depth = np.asarray(self.depth, dtype=np.float64)
        if depth.ndim != 2 or min(depth.shape) < 2:
            raise ValueError("depth must be a two-dimensional image of at least 2 x 2")
        rgb = _rgb_float(self.rgb)
        if rgb.shape[:2] != depth.shape:
            raise ValueError("rgb and depth must be aligned and have identical H x W dimensions")
        if self.mask is None:
            supplied = np.ones(depth.shape, dtype=bool)
        else:
            supplied = validate_mask(self.mask, depth.shape)
        valid = supplied & np.isfinite(depth) & (depth > 0)
        if valid.sum() < 4:
            raise ValueError("at least four finite, positive, masked depth samples are required")
        if self.color_space not in ("srgb", "linear"):
            raise ValueError("color_space must be 'srgb' or 'linear'")
        if not isinstance(self.depth_unit, str) or not self.depth_unit.strip():
            raise ValueError("depth_unit must be a nonempty descriptive string")
        self.depth = np.where(valid, depth, 0.)
        self.mask, self.rgb, self.K = valid, rgb, validate_intrinsics(self.K)

    @property
    def intensity(self):
        c = self.rgb
        if self.color_space == "srgb":
            c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
        return c @ np.array([.2126, .7152, .0722])

    def subsample(self, stride):
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        K = np.diag([1/stride, 1/stride, 1.]) @ self.K
        return RGBDFrame(self.depth[::stride, ::stride], self.rgb[::stride, ::stride], K,
                         self.mask[::stride, ::stride], self.color_space, self.depth_unit)


def _scalar_string(value, default):
    if value is None:
        return default
    value = np.asarray(value)
    if value.size != 1:
        raise ValueError("metadata strings must be scalar values")
    out = value.item()
    return out.decode() if isinstance(out, bytes) else str(out)


def load_npz(filename, *, color_space=None, depth_unit=None):
    with np.load(filename, allow_pickle=False) as data:
        missing = {"depth", "rgb", "K"} - set(data.files)
        if missing:
            raise ValueError("NPZ is missing keys: " + ", ".join(sorted(missing)))
        return RGBDFrame(data["depth"], data["rgb"], data["K"], data.get("mask"),
                         color_space or _scalar_string(data.get("color_space"), "srgb"),
                         depth_unit or _scalar_string(data.get("depth_unit"), "unspecified input units"))


def _mat_variable(filename, key):
    try:
        data = loadmat(filename, variable_names=[key])
    except (ValueError, NotImplementedError) as exc:
        raise ValueError("Expected an ordinary MATLAB v4/v5 MAT file; v7.3/HDF5 is unsupported") from exc
    if key not in data:
        raise ValueError(f"MAT file does not contain required variable {key!r}")
    value = data[key]
    if not np.issubdtype(value.dtype, np.number) and value.dtype != bool:
        raise ValueError(f"MAT variable {key!r} must be a numeric/binary array")
    return value


def load_mat_frame(depth_file, color_file, calibration_file, mask_file=None, *,
                   depth_key="z_im", intrinsic_key="K", mask_key="mask",
                   color_space="srgb", depth_unit="unspecified input units",
                   depth_scale=1., principal_point_origin="zero"):
    if not np.isfinite(depth_scale) or depth_scale <= 0:
        raise ValueError("depth_scale must be finite and positive")
    depth = _mat_variable(depth_file, depth_key).astype(np.float64) * depth_scale
    K = _mat_variable(calibration_file, intrinsic_key).astype(np.float64)
    K = validate_intrinsics(K)
    if principal_point_origin == "one":
        K[0, 2] -= 1; K[1, 2] -= 1
    elif principal_point_origin != "zero":
        raise ValueError("principal_point_origin must be 'zero' or 'one'")
    mask = _mat_variable(mask_file, mask_key) if mask_file is not None else None
    with Image.open(color_file) as image:
        rgb = np.asarray(image.convert("RGB"))
    return RGBDFrame(depth, rgb, K, mask, color_space, depth_unit)


def write_ply(filename, depth, K, rgb, mask):
    xyz = backproject(depth, K, mask)[mask]
    colors = np.rint(np.clip(rgb[mask], 0, 1) * 255).astype(np.uint8)
    with Path(filename).open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\ncomment Camera coordinates: +X right +Y down +Z away\n")
        stream.write(f"element vertex {len(xyz)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(xyz, colors):
            stream.write(" ".join([*(f"{x:.12g}" for x in point), *(str(int(c)) for c in color)]) + "\n")


def save_result(directory, frame, result):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    arrays.update(depth_input=frame.depth, rgb=frame.rgb, K=frame.K, mask=frame.mask,
                  depth_unit=np.asarray(frame.depth_unit), color_space=np.asarray(frame.color_space))
    np.savez_compressed(directory / "result.npz", **arrays)
    write_ply(directory / "refined.ply", result["depth_refined"], frame.K, frame.rgb, frame.mask)
    with (directory / "metrics.json").open("w") as stream:
        json.dump(result["metrics"], stream, indent=2, allow_nan=False); stream.write("\n")
