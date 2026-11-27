"""Own analytic Lambertian fixtures; no original release data or artwork."""

import numpy as np
from scipy.ndimage import gaussian_filter
from .io import RGBDFrame


def fixture(width=48, height=40, seed=0, noise_sigma=.012):
    if width < 12 or height < 12:
        raise ValueError("synthetic fixture requires width/height >=12")
    fx, fy = width*1.5, height*1.6
    cx, cy = (width-1)/2, (height-1)/2
    v, u = np.indices((height, width)); x, y = (u-cx)/fx, (v-cy)/fy
    g = np.exp(-.5*((x+.035)**2/.11**2 + (y-.025)**2/.13**2))
    truth = 1. + .05*g + .012*np.sin(24*x)*np.cos(21*y)
    zx = -.05*g*(x+.035)/.11**2 + .012*24*np.cos(24*x)*np.cos(21*y)
    zy = -.05*g*(y-.025)/.13**2 - .012*21*np.sin(24*x)*np.sin(21*y)
    zu, zv = zx/fx, zy/fy
    # Analytic continuous tangents, independent of the solver's difference matrices.
    pu = np.stack([truth/fx+x*zu, y*zu, zu], axis=-1)
    pv = np.stack([x*zv, truth/fy+y*zv, zv], axis=-1)
    normals = np.cross(pv, pu); normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    lighting = np.array([.35, -.25, -.55, .22])
    intensity = normals @ lighting[:3] + lighting[3]
    if np.any((intensity < 0) | (intensity > 1)):
        raise ValueError("synthetic illumination unexpectedly falls outside [0,1]")
    rgb = np.repeat(intensity[..., None], 3, axis=-1)
    mask = (x/.31)**2 + (y/.29)**2 < 1
    mask[height//2-1:height//2+2, width//2-1:width//2+2] = False
    noisy = gaussian_filter(truth, 1.1) + np.random.default_rng(seed).normal(0, noise_sigma, truth.shape)
    noisy[~mask] = 0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    return RGBDFrame(noisy, rgb, K, mask, "linear", "m"), truth, lighting


def error_metrics(depth, truth, mask):
    error = np.asarray(depth)[mask]-np.asarray(truth)[mask]
    return {"rmse": float(np.sqrt(np.mean(error**2))), "median_absolute": float(np.median(np.abs(error))),
            "p90_absolute": float(np.percentile(np.abs(error), 90)), "pixels": int(mask.sum()), "unit": "m"}
