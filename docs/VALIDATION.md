# Validation — 2026-11-27

These results concern the new Python CPU reference. The original MATLAB
P-code solver was not executed: MATLAB/Octave was unavailable in this check.
There is no numerical comparison against the protected solver, original paper
benchmark reproduction or real-time claim.

## Package and regression checks

The installed package passed 48 parametrized pytest cases on macOS with
Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. These are software
and small numerical checks, not 48 scenes or benchmark experiments. Twenty
cases are combinations of invalid mask values and public geometry operations;
other cases cover calibrated/skewed projection, analytic plane normals, holes,
depth filtering, color response, MAT/NPZ loading, unit scaling, output formats,
synthetic refinement, lighting degeneracy and explicit solver-budget failures.

Wheel and source-distribution inspection confirmed the MIT license and CLI
entry point are installed and that no protected original code, image or data
archive is bundled. Installed console/module commands, help/error handling and
a generated-input run were exercised. The original fetch tool verified the
archive SHA256 and all 18 file hashes without altering the files.

Reproduce the public checks with:

```sh
python -m pip install './updated[test]'
python -m pytest updated/tests -q
rgbd-reference demo --output artifacts/demo
```

The [CI workflow](../.github/workflows/validate.yml) runs the installed-package
tests and demo on Ubuntu/Python 3.10 and 3.12, and macOS/Python 3.12. It records
dependency versions and retains only generated synthetic outputs. See the
[actual workflow runs](https://github.com/twerdster/rgbd-fusion/actions/workflows/validate.yml)
for job status. Windows, browser, mobile and GPU execution are not established.

[Run 46063188550](https://github.com/twerdster/rgbd-fusion/actions/runs/46063188550)
passed all three jobs for source commit `b850280`:

| CI target | Python | NumPy / SciPy / Pillow | Result |
| --- | --- | --- | --- |
| Ubuntu | 3.10.22 | 2.2.6 / 1.15.3 / 12.3.0 | 48 cases and demo passed |
| Ubuntu | 3.12.16 | 2.5.5 / 1.18.1 / 13.0.0 | 48 cases and demo passed |
| macOS | 3.12 | 2.5.5 / 1.18.1 / 13.0.0 | 48 cases and demo passed |

Each job installed the package, passed dependency checks and retained its
synthetic outputs. Cross-platform floating-point outputs differ slightly;
passing the numerical tolerances does not imply bit-identical results.

## Synthetic depth errors

The default demo is one analytic 48×40 diffuse surface, with 1,283 selected
pixels, a hole, additive depth noise and known lighting
`[0.35, -0.25, -0.55, 0.22]`. Intensity is linear and depth is in metres.
Continuous analytic tangents generate the image; the solver uses discrete
perspective vertex normals. No original data, trained model or protected code
is involved.

Independent checks varied only the depth-noise seed on this same surface.
All used the default 100-evaluation budget and supplied lighting. RMSE is
computed over the selected pixels against the generated depth truth:

| Noise seed | Input RMSE (m) | Bilateral RMSE (m) | Refined RMSE (m) | Depth termination |
| --- | ---: | ---: | ---: | --- |
| 0 | 0.0120531 | 0.00433629 | 0.00247742 | ftol, 66 evaluations |
| 1 | 0.0123545 | 0.00441617 | 0.00209645 | ftol, 25 evaluations |
| 2 | 0.0121390 | 0.00424049 | 0.00287627 | Budget exhausted, 100 evaluations |
| 3 | 0.0116923 | 0.00411430 | 0.00274340 | ftol, 61 evaluations |
| 4 | 0.0120351 | 0.00411351 | 0.00234959 | ftol, 77 evaluations |

All five runs retained finite positive selected depths, zero depth outside the
mask, default ±20% depth bounds and decreasing objectives. They establish a
limited controlled example, not diversity of scenes, recovered detail under
unknown lighting or general photographic accuracy. Seed 2 remains explicitly
unconverged despite its lower depth error. Three regression cases additionally
exercise seeds 0, 7 and 23; these are the same surface with different noise.

The [published demo metrics](validation/synthetic-seed0.json) and
[image](images/synthetic-demo.png) come from the actual default command.
[Independent numeric records](validation/independent-runs.json) contain the
five seed results and the following operational checks without original data.

## Original sample inputs, new implementation

Both unchanged author-provided scenes were loaded locally, explicitly sampled
with stride 8, and run with `bilateral`, `diffuse` and `piecewise`. The selected
domain is the supplied object mask, which differs from the original driver's
rendering-only mask use. Color was explicitly treated as sRGB and calibration
as zero-based. The archived metadata does not establish actual camera response,
principal-point origin or calibrated depth units. Results retain unspecified
source units; no accuracy metric is available.

| Scene | Sampled shape | Selected pixels | Diffuse depth stage | Piecewise depth stage | Piecewise material stage |
| --- | --- | ---: | --- | --- | --- |
| Cheeseburger | 64×64 | 1,629 | Budget exhausted at 100 | ftol at 78 | Albedo LSQR limit at 500 |
| Mannequin | 60×80 | 1,207 | Budget exhausted at 100 | ftol at 18 | Albedo LSQR limit at 500 |

All six runs produced finite positive selected depths and valid masks. The
four nonlinear runs decreased their recorded objective and respected the depth
bounds. Both material fits remain unresolved even though the later depth stage
converged. This is operational/numerical evidence only: neither photographic
ground truth nor original-solver outputs were supplied. Original sample files
and derived sample images are not redistributed.

See [method limitations](METHOD.md) before interpreting any result. In
particular, regularized material estimates and lower residuals do not prove
accurate reflectance, illumination or recovered surface geometry.
