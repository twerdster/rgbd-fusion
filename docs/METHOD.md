# Method and limitations

## Inputs and coordinates

The input is one registered RGB/depth pair and its 3×3 pinhole intrinsic matrix
`K`. RGB must be uint8 or finite floating-point values in [0,1]. Depth is a
two-dimensional positive finite axial-Z image; zero, negative and nonfinite
samples are excluded. An optional binary mask further restricts the domain.
The program does not estimate registration or calibration, fill missing depth,
remove occlusions, or segment an object.

Pixel centers are indexed from zero. Backprojection uses
`X(u,v) = depth(u,v) * inverse(K) @ [u,v,1]`. Camera axes are X right, Y down,
Z away; normals face the camera. Intrinsic skew is supported. MATLAB principal
points expressed with one-based pixel indexing require an explicit conversion;
file format alone does not determine their indexing convention.

Depth outputs retain the input units. No unrecorded assumption that an old
sample is in millimetres is made. RGB values are treated as sRGB unless linear
intensity is explicitly selected. Black RGB remains a valid observation; the
program does not silently change it to a nonzero value. Unknown camera response,
exposure, shadows or missing color can invalidate the photometric model.

## Relationship to the paper

The [CVPR 2015 paper](https://royorel.github.io/projectpage/rgbd_fusion.pdf)
describes lighting/albedo estimation followed by direct depth refinement. The
new code uses those published concepts to construct a small CPU reference.
It is neither a translation of the protected MATLAB numerical functions nor
a reconstruction of their exact behavior. Numerical solver details and
regularization choices are documented in the new source.

The implemented operator chain is:

1. Restrict the domain to valid selected depths, and compute a mask-aware
   bilateral depth estimate. Normalize depths by their median for optimization.
2. Backproject the bilateral estimate and form perspective vertex normals from
   local finite differences. Fit four first-order lighting coefficients
   `[nx, ny, nz, constant]` by least squares, or use supplied coefficients.
3. In `diffuse` mode, assume unit albedo and no additive light. In experimental
   `piecewise` mode, fit albedo and an additive component using separate sparse
   least-squares systems with color/depth-weighted graph regularization. These
   are fixed during the following depth solve.
4. Refine depth using SciPy bounded trust-region least squares with a sparse
   finite-difference Jacobian. The residual concatenates intensity mismatch,
   deviation from the measured depth and a four-neighbour graph-Laplacian term.
   The default bounds limit change to 20% of each measured depth.
5. Restore input depth units and write arrays, point coordinates and metrics.

The paper's depth approximation and accelerated optimization are not reproduced:
the new code uses perspective vertex normals and SciPy TRF/LSMR rather than the
paper's orthographic depth expression and IRLS update. Material estimates are
regularized approximations, not a verified separation of actual reflectance and
specular illumination. `bilateral` mode performs only the depth filter and
does not claim shading refinement.

The geometric derivatives operate inside the selected depth domain. An edge
is not differentiated across a missing pixel. A bilateral depth baseline is
also retained so any reported synthetic error can be compared with both the
input and ordinary depth smoothing.

## What the tests establish

Known-geometry synthetic inputs permit actual depth error measurement.
Photographic examples without ground truth permit input/output and numerical
checks only. A lower optimization objective need not mean a more accurate
surface. Texture, albedo, lighting and shape are ambiguous from one image;
diffuse uniform-albedo examples do not establish general scene performance.

Refinement is deliberately limited to 10,000 valid pixels by default. Explicit
subsampling changes the problem resolution and the intrinsic matrix; it is not
a full-resolution run. `metrics.json` records the selected method, lighting
source/rank, configuration, objective values, evaluation count and optimizer
termination. Reaching the evaluation budget can produce a finite result with
`optimizer_success: false`. Objective descent alone does not establish solver
convergence or depth accuracy. The CLI reports that distinction.

`piecewise` also records `material_fit_success` and each albedo/additive LSQR
stop code, iteration count and residual. A material solve can exhaust its
separate budget even when the following nonlinear depth solve converges. The
CLI warns about unresolved material fits; the final depth status does not
override them.

The material fits floor initial predicted shading at `1e-4` and clamp fitted
albedo to `[0.05, 5]`. The later depth residual uses the signed lighting
polynomial with those materials frozen. These are separate heuristic stages,
not a jointly minimized photometric objective or exact constrained material
optimum. Nonpositive fitted lighting can violate the diffuse interpretation.

This implementation does not handle the separate CVPR 2016 specular/IR method,
learn a model, provide calibrated uncertainty, reproduce paper benchmarks or
claim real-time operation. It requires CPU Python dependencies and does not
provide a browser, mobile application or GPU kernel.
