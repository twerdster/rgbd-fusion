"""Independent sparse CPU refinement inspired by the public CVPR 2015 equations.

This uses perspective vertex normals and SciPy trust-region least squares, not
the release's protected implementation or its accelerated update scheme.
"""

from dataclasses import asdict, dataclass
import time
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import lsqr
from .geometry import Domain, camera_rays, validate_mask


@dataclass
class RefinementConfig:
    bilateral_radius: int = 2
    bilateral_spatial: float = 1.3
    bilateral_range_fraction: float = .03
    photometric_sigma: float = .025
    depth_sigma_fraction: float = .02
    smooth_sigma_fraction: float = .01
    photometric_weight: float = 1.
    depth_weight: float = 1.
    smooth_weight: float = .03
    max_relative_change: float = .2
    max_nfev: int = 100
    max_pixels: int = 10000
    albedo_smoothing: float = .1
    beta_smoothing: float = 1.
    beta_ridge: float = 10.
    material_maxiter: int = 500
    color_sigma: float = .15
    color_edge_squared: float = .05

    def validate(self):
        positive = ["bilateral_spatial", "bilateral_range_fraction", "photometric_sigma",
                    "depth_sigma_fraction", "smooth_sigma_fraction", "depth_weight",
                    "color_sigma", "beta_ridge"]
        nonnegative = ["photometric_weight", "smooth_weight", "albedo_smoothing",
                       "beta_smoothing", "color_edge_squared"]
        for key in positive + nonnegative:
            value = getattr(self, key)
            if not np.isfinite(value) or value < 0 or (key in positive and value == 0):
                raise ValueError(f"invalid configuration value for {key}")
        if not 0 < self.max_relative_change < 1:
            raise ValueError("max_relative_change must be between zero and one")
        for key, minimum in [("bilateral_radius", 0), ("max_nfev", 1), ("max_pixels", 4),
                             ("material_maxiter", 1)]:
            if not isinstance(getattr(self, key), int) or getattr(self, key) < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")


def bilateral_depth(depth, mask, *, radius=2, sigma_spatial=1.3, sigma_range=.03):
    """Mask-aware bilateral average; invalid holes stay zero and never contribute."""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2:
        raise ValueError("depth/mask must be matching H x W arrays")
    mask = validate_mask(mask, depth.shape)
    if (not isinstance(radius, int) or radius < 0 or not np.isfinite(sigma_spatial)
            or not np.isfinite(sigma_range) or sigma_spatial <= 0 or sigma_range <= 0):
        raise ValueError("bilateral radius/sigmas must be valid positive parameters")
    valid = mask & np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.)
    numerator, denominator = np.zeros_like(z), np.zeros_like(z)
    h, w = z.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if abs(dy) >= h or abs(dx) >= w:
                continue
            dst = (slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx)))
            src = (slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx)))
            pair = valid[dst] & valid[src]
            exponent = -(dx*dx + dy*dy)/(2*sigma_spatial**2) - (z[src]-z[dst])**2/(2*sigma_range**2)
            weight = np.exp(exponent) * pair
            numerator[dst] += weight * z[src]
            denominator[dst] += weight
    out = np.zeros_like(z)
    np.divide(numerator, denominator, out=out, where=valid & (denominator > 0))
    return out


def weighted_laplacian(frame, domain, normalized_depth, config):
    """Four-neighbour color/depth weights, related to equations (4)-(6)."""
    rows, cols, values = [], [], []
    colors = frame.rgb[frame.mask]
    for v, u in np.argwhere(frame.mask):
        i = int(domain.index[v, u]); degree = 0.
        for y, x in [(v-1, u), (v+1, u), (v, u-1), (v, u+1)]:
            if not (0 <= y < frame.mask.shape[0] and 0 <= x < frame.mask.shape[1] and frame.mask[y, x]):
                continue
            j = int(domain.index[y, x]); difference = float(np.sum((colors[i]-colors[j])**2))
            if difference > config.color_edge_squared:
                continue
            weight = float(np.exp(-difference/(2*config.color_sigma**2)
                                  -(normalized_depth[i]-normalized_depth[j])**2
                                  /(2*config.bilateral_range_fraction**2)))
            degree += weight; rows.append(i); cols.append(j); values.append(-weight)
        rows.append(i); cols.append(i); values.append(degree)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(colors), len(colors)))


def fit_lighting(normals, intensity, good, known=None):
    """First-order SH polynomial [nx,ny,nz,1], fitted by ordinary least squares."""
    design = np.column_stack([normals, np.ones(len(normals))])
    if good.sum() < 4:
        raise ValueError("at least four locally supported normals are needed for shading refinement")
    coefficients, _, rank, _ = np.linalg.lstsq(design[good], intensity[good], rcond=None)
    if known is not None:
        coefficients = np.asarray(known, dtype=float)
        if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
            raise ValueError("lighting must contain four finite [nx,ny,nz,constant] coefficients")
    return coefficients, int(rank), design @ coefficients


def fit_materials(frame, domain, normalized_depth, shading, good, intensity, config):
    """Separate regularized albedo/additive fits inspired by equations (7)-(8)."""
    count = len(shading); weights = good.astype(float)
    S = np.maximum(shading, 1e-4)
    L = weighted_laplacian(frame, domain, normalized_depth, config)
    albedo_system = sparse.vstack([sparse.diags(weights*S), np.sqrt(config.albedo_smoothing)*L], format="csr")
    rho_solve = lsqr(albedo_system, np.r_[weights*intensity, np.zeros(count)],
                     atol=1e-9, btol=1e-9, iter_lim=config.material_maxiter)
    rho = np.clip(rho_solve[0], .05, 5.)
    beta_system = sparse.vstack([sparse.diags(weights), np.sqrt(config.beta_smoothing)*L,
                                 np.sqrt(config.beta_ridge)*sparse.eye(count)], format="csr")
    beta_solve = lsqr(beta_system, np.r_[weights*(intensity-rho*S), np.zeros(2*count)],
                      atol=1e-9, btol=1e-9, iter_lim=config.material_maxiter)
    # LSQR condition/iteration limits are not convergence, even if the subsequent
    # nonlinear depth solve satisfies its separate stopping criterion.
    info = {"material_fit_success": bool(all(s[1] in (0, 1, 2, 4, 5)
                                              for s in (rho_solve, beta_solve))),
            "albedo_clamped_pixels": int(np.sum((rho_solve[0] < .05) | (rho_solve[0] > 5.)))}
    for label, solve in [("albedo", rho_solve), ("beta", beta_solve)]:
        info.update({label+"_lsqr_stop": int(solve[1]), label+"_lsqr_iterations": int(solve[2]),
                     label+"_residual_norm": float(solve[3]),
                     label+"_normal_residual_norm": float(solve[7])})
    return rho, beta_solve[0], info


def refine(frame, config=None, *, method="diffuse", lighting=None):
    config = config or RefinementConfig(); config.validate()
    if method not in ("bilateral", "diffuse", "piecewise"):
        raise ValueError("method must be bilateral, diffuse or piecewise")
    started = time.perf_counter()
    count = int(frame.mask.sum()); scale = float(np.median(frame.depth[frame.mask]))
    if method != "bilateral" and count > config.max_pixels:
        raise ValueError(f"reference refinement is limited to {config.max_pixels} valid pixels; explicitly subsample first")
    domain = Domain.build(frame.mask)
    rays = camera_rays(frame.depth.shape, frame.K)[frame.mask]
    baseline = bilateral_depth(frame.depth, frame.mask, radius=config.bilateral_radius,
                               sigma_spatial=config.bilateral_spatial,
                               sigma_range=config.bilateral_range_fraction*scale)
    raw, initial = frame.depth[frame.mask]/scale, baseline[frame.mask]/scale
    normals, good = domain.normals(initial, rays)
    intensity = frame.intensity[frame.mask]
    rho, beta, coefficients = np.ones(count), np.zeros(count), np.zeros(4)
    fit_info = {}; result_depth = initial.copy()
    metrics = {"implementation": "new independent CPU reference; not the protected MATLAB solver",
               "method": method, "shape": list(frame.depth.shape), "valid_pixels": count,
               "normal_supported_pixels": int(good.sum()), "depth_unit": frame.depth_unit,
               "color_space": frame.color_space, "depth_normalization_scale": scale,
               "black_rgb_valid_pixels": int(np.sum(np.all(frame.rgb == 0, axis=-1) & frame.mask)),
               "configuration": asdict(config), "objective_initial": None, "objective_final": None,
               "optimizer_success": None, "paper_reproduction": False,
               "limits": ["Aligned calibrated single RGB-D input is required; no registration or hole filling.",
                          "No protected-code equivalence, paper performance or real-time result is established.",
                          "Shape/albedo/lighting ambiguity, cast shadows and specularities can produce artifacts."]}
    if method != "bilateral":
        coefficients, rank, shading = fit_lighting(normals, intensity, good, lighting)
        metrics.update(lighting_source="supplied" if lighting is not None else "estimated first-order SH",
                       lighting_design_rank=rank)
        if rank < 4 and lighting is None:
            metrics["limits"].append("Lighting is rank-deficient on this geometry; the fitted minimum-norm coefficients are not uniquely identified.")
        if method == "piecewise":
            rho, beta, fit_info = fit_materials(frame, domain, initial, shading, good, intensity, config)
            metrics["material_fit_success"] = fit_info["material_fit_success"]
            if not fit_info["material_fit_success"]:
                metrics["limits"].append("A material LSQR fit reached an iteration or conditioning limit; material estimates remain unresolved independently of depth-optimizer status.")
        photo = np.flatnonzero(good)
        photo_scale = np.sqrt(config.photometric_weight)/config.photometric_sigma
        depth_scale = np.sqrt(config.depth_weight)/config.depth_sigma_fraction
        smooth_scale = np.sqrt(config.smooth_weight)/config.smooth_sigma_fraction

        def residual(z):
            n, _ = domain.normals(z, rays)
            predicted = rho*(n @ coefficients[:3] + coefficients[3]) + beta
            return np.r_[photo_scale*(predicted[photo]-intensity[photo]),
                         depth_scale*(z-raw), smooth_scale*(domain.laplacian @ z)]

        support = (abs(domain.du)+abs(domain.dv)+sparse.eye(count)).astype(bool).tocsr()
        sparsity = sparse.vstack([support[photo], sparse.eye(count), domain.laplacian.astype(bool)], format="csr")
        lower, upper = raw*(1-config.max_relative_change), raw*(1+config.max_relative_change)
        margin = (upper-lower)*1e-9
        initial = np.clip(initial, lower+margin, upper-margin)
        objective_initial = float(np.dot(residual(initial), residual(initial)))
        solved = least_squares(residual, initial, jac="2-point", jac_sparsity=sparsity,
                               bounds=(lower, upper), method="trf", tr_solver="lsmr",
                               x_scale="jac", ftol=1e-6, xtol=1e-6, gtol=1e-6,
                               max_nfev=config.max_nfev, tr_options={"maxiter": 150})
        final = residual(solved.x); objective_final = float(np.dot(final, final))
        if not np.isfinite(solved.x).all() or objective_final > objective_initial*(1+1e-8)+1e-10:
            raise RuntimeError("numerical refinement failed to maintain a finite non-increasing objective")
        result_depth = solved.x
        metrics.update(objective_initial=objective_initial, objective_final=objective_final,
                       optimizer_success=bool(solved.success), optimizer_status=int(solved.status),
                       optimizer_message=str(solved.message), nfev=int(solved.nfev), njev=int(solved.njev or 0),
                       lighting_coefficients=coefficients.tolist(), material_fit=fit_info)
    final_normals, final_good = domain.normals(result_depth, rays)
    predicted = rho*(final_normals @ coefficients[:3] + coefficients[3])+beta
    metrics["elapsed_seconds"] = time.perf_counter()-started
    metrics["finite_positive_output"] = bool(np.isfinite(result_depth).all() and np.all(result_depth > 0))
    out = {"metrics": metrics, "depth_bilateral": baseline, "lighting_coefficients": coefficients}
    for key, values, shape in [("depth_refined", result_depth*scale, frame.depth.shape),
                               ("albedo", rho, frame.depth.shape), ("additive_light", beta, frame.depth.shape),
                               ("predicted_intensity", predicted, frame.depth.shape),
                               ("normals_refined", final_normals, frame.depth.shape+(3,))]:
        image = np.zeros(shape); image[frame.mask] = values
        if key == "normals_refined":
            image[~frame.mask] = np.nan; image[frame.mask & ~_image_mask(frame.mask, final_good)] = np.nan
        out[key] = image
    out["normal_mask"] = _image_mask(frame.mask, final_good)
    return out


def _image_mask(mask, values):
    image = np.zeros(mask.shape, dtype=bool); image[mask] = values
    return image
