# Install and run

Use Python 3.10 or later in a virtual environment. NumPy, SciPy and Pillow are
CPU dependencies; no trained weights, GPU runtime or original archive is
required for the synthetic demo.

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS/Linux or
`.venv\Scripts\Activate.ps1` in Windows PowerShell, then:

```sh
python -m pip install './updated[test]'
rgbd-reference --help
rgbd-reference demo --output artifacts/demo
python -m pytest updated/tests -q
```

The demo creates an original analytic diffuse surface, synthetic intensity,
noisy depth and a mask containing a hole. Its default lighting coefficients are
known, rather than inferred from a photograph. It writes input/truth NPZ files,
`comparison.png`, `result.npz`, `refined.ply` and `metrics.json`. All displayed
depth errors refer to this synthetic surface in metres. The image is a
numerical illustration, not a photographed reconstruction or paper benchmark.

## Your own aligned input

Supply an NPZ containing `depth` (H×W), `rgb` (H×W×3) and `K` (3×3). Optional
keys are `mask` (binary H×W), `color_space` (`srgb` or `linear`) and `depth_unit`
(a descriptive scalar string). Object arrays are not accepted. For example:

```python
import numpy as np

np.savez_compressed("input.npz", depth=depth, rgb=rgb, K=K, mask=mask,
                    color_space="srgb", depth_unit="mm")
```

```sh
rgbd-reference refine input.npz --output artifacts/result
rgbd-reference refine input.npz --method bilateral --output artifacts/bilateral
rgbd-reference refine input.npz --method piecewise --output artifacts/piecewise
```

`diffuse` is the default: it assumes uniform unit albedo. `piecewise` adds
experimental regularized albedo/additive-light fits. Select a method based on
its assumptions; texture or highlights can produce false geometry. Consult
[the method notes](METHOD.md) before interpreting the output.

Use `--stride 8` to sample every eighth pixel and scale `K` accordingly for a
bounded CPU experiment. This lowers resolution and is not a substitute for a
full-resolution evaluation. The default refinement limit is 10,000 valid
pixels. `--max-nfev` sets the depth solver's evaluation budget. Always inspect
termination and objective values in `metrics.json`.
For `piecewise`, inspect `material_fit_success` and the separate LSQR diagnostics
as well as the final depth optimizer status.

## MATLAB-format sample input

The loader supports ordinary MATLAB v4/v5 files, not v7.3/HDF5. Its default
variables are `z_im`, `K` and `mask`. It loads registered RGB from a separate
image file:

```sh
rgbd-reference refine-mat --depth sample_depth.mat --color sample_color.tif \
  --calibration sample_calib.mat --mask sample_mask.mat \
  --stride 8 --output artifacts/mat-result
```

These filenames are illustrative. The [original release](../original/README.md)
can be obtained locally under its existing terms; it is not installed as a
package dependency. Do not combine one scene's depth/calibration with another
scene's RGB. Choose the principal-point origin, color space and depth units
explicitly when known; consult `rgbd-reference refine-mat --help` for overrides.

The mask is part of this new implementation's numerical domain. The historical
driver used its mask only for rendering, so a masked run is a separate modeling
choice. Black RGB is retained as valid intensity; missing color should be
excluded using the mask rather than silently replaced. Sample depth units and
camera photometry have not been independently calibrated here.

## Read the outputs

`result.npz` retains input depth, RGB, `K`, mask and metadata alongside bilateral
and refined depth, normals and model arrays. `refined.ply` contains colored
vertices in the camera frame and input depth units. It is a point cloud, not a
watertight mesh. `metrics.json` distinguishes supplied/estimated lighting,
supported normals, optimizer status and the scope of any synthetic errors.

A positive finite output and lower objective do not establish accuracy. A
budget-limited result with `optimizer_success: false` has not satisfied the
solver's convergence criteria. Keep that status when comparing experiments.
