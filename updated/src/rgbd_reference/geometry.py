"""Zero-based pinhole geometry and mask-local finite differences, written anew."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse


def validate_mask(mask, shape=None):
    """Reject nonbinary/nonfinite mask values rather than silently selecting them."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or (shape is not None and mask.shape != shape):
        raise ValueError("mask must be a two-dimensional array matching depth shape")
    if not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must contain only finite binary 0/1 values")
    return mask.astype(bool, copy=True)


def validate_intrinsics(K):
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("K must be a finite 3 x 3 pinhole intrinsic matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError("K requires positive focal lengths and last row [0, 0, 1]")
    if not np.isclose(K[1, 0], 0):
        raise ValueError("K must be upper triangular; image skew K[0,1] is supported")
    return K.copy()


def camera_rays(shape, K):
    """r(u,v) = inv(K) [u,v,1], with u=0..W-1 and v=0..H-1."""
    K = validate_intrinsics(K)
    v, u = np.indices(shape, dtype=np.float64)
    pixels = np.stack([u, v, np.ones(shape)], axis=-1)
    rays = pixels @ np.linalg.inv(K).T
    return rays / rays[..., 2, None]


def backproject(depth, K, mask=None):
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth must have shape H x W")
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= validate_mask(mask, depth.shape)
    xyz = camera_rays(depth.shape, K) * np.where(valid, depth, 0)[..., None]
    xyz[~valid] = np.nan
    return xyz


@dataclass
class Domain:
    mask: np.ndarray
    index: np.ndarray
    du: sparse.csr_matrix
    dv: sparse.csr_matrix
    laplacian: sparse.csr_matrix
    normal_support: np.ndarray

    @classmethod
    def build(cls, mask):
        mask = validate_mask(mask)
        index = np.full(mask.shape, -1, dtype=np.int64)
        index[mask] = np.arange(mask.sum())
        size = int(mask.sum())
        derivative = []
        supports = []
        for axis in (1, 0):
            rows, cols, vals, support = [], [], [], np.zeros(size, dtype=bool)
            for v, u in np.argwhere(mask):
                row = int(index[v, u])
                a = (v - (axis == 0), u - (axis == 1))
                b = (v + (axis == 0), u + (axis == 1))
                left = (a[0] >= 0 and a[1] >= 0 and mask[a])
                right = (b[0] < mask.shape[0] and b[1] < mask.shape[1] and mask[b])
                if left and right:
                    terms = [(int(index[a]), -.5), (int(index[b]), .5)]
                elif right:
                    terms = [(row, -1.), (int(index[b]), 1.)]
                elif left:
                    terms = [(int(index[a]), -1.), (row, 1.)]
                else:
                    terms = []
                support[row] = bool(terms)
                for col, value in terms:
                    rows.append(row); cols.append(col); vals.append(value)
            derivative.append(sparse.csr_matrix((vals, (rows, cols)), shape=(size, size)))
            supports.append(support)
        # A degree-normalized four-neighbour graph Laplacian. No edge crosses a hole.
        rows, cols, vals = [], [], []
        for v, u in np.argwhere(mask):
            row = int(index[v, u])
            neighbours = [(v-1, u), (v+1, u), (v, u-1), (v, u+1)]
            neighbours = [(y, x) for y, x in neighbours
                          if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]]
            if neighbours:
                rows.append(row); cols.append(row); vals.append(1.)
                for y, x in neighbours:
                    rows.append(row); cols.append(int(index[y, x])); vals.append(-1 / len(neighbours))
        lap = sparse.csr_matrix((vals, (rows, cols)), shape=(size, size))
        return cls(mask, index, derivative[0], derivative[1], lap, supports[0] & supports[1])

    def normals(self, depths, rays):
        points = np.asarray(depths)[:, None] * rays
        pu, pv = self.du @ points, self.dv @ points
        normal = np.cross(pv, pu)  # a fronto-parallel plane faces the camera: nz=-1
        length = np.linalg.norm(normal, axis=1)
        good = self.normal_support & np.isfinite(length) & (length > 1e-15)
        normal /= np.maximum(length[:, None], 1e-15)
        normal[~good] = [0, 0, -1]
        return normal, good


def normals_from_depth(depth, K, mask=None):
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth must have shape H x W")
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= validate_mask(mask, depth.shape)
    domain = Domain.build(valid)
    result = np.full(depth.shape + (3,), np.nan)
    normal, good = domain.normals(depth[valid], camera_rays(depth.shape, K)[valid])
    result[valid] = np.where(good[:, None], normal, np.nan)
    good_image = np.zeros(depth.shape, dtype=bool); good_image[valid] = good
    return result, good_image
