# Maintain the RGBD-Fusion reference

Read SUMMARY.md first, then README.md and docs/{USAGE,METHOD,VALIDATION}.md. Preserve the original/updated distinction, authors and license scopes. Never decompile protected P-code or imply equivalence to an unexecuted original solver. No original data or derived original-sample figures may be staged; only independent synthetic figures/evidence belong here. Keep original/vendor/, original/downloads/ and original/.fetch-*/ ignored.

In an activated Python 3.10+ environment:

```sh
python -m pip install './updated[test]'
python -m pytest updated/tests -q
rgbd-reference demo --output artifacts/demo
```

CI tests the installed package on Ubuntu/Python 3.10 and 3.12 and macOS/Python 3.12. After package/documentation changes rebuild the package, check installed help/license/files, and inspect actual CI status. Keep the public README short and detailed commands/reports in docs/. When changing synthetic code, regenerate docs/images/synthetic-demo.png and docs/validation/synthetic-seed0.json using the actual demo and check labels/units against metrics. Re-run relevant independent numerical evidence when solver behavior changes; never invent results.

Check geometry with calibrated/skewed reprojection and independent plane normals, masks/holes, depth-unit covariance, actual ground-truth synthetic errors and output formats. Distinguish invalid-input parametrizations from scenes, objective descent from accuracy, TRF depth termination from material LSQR termination, and subsampled operational checks from full-resolution/paper benchmarks. Record failures and budgets explicitly. No training, GPU/model downloads, credentials, personal paths or machine-specific product instructions.

Before each commit review/sync these context files and docs, inspect staged paths and license boundaries, and use Aaron Wetzler <409920+twerdster@users.noreply.github.com>. Publish normally, verify the public repository/CI, and then link from the academic website with the independent-reference qualification.

Verified publication: dedicated repository is public; installed-package tests and synthetic demo passed all three CI targets in run 46063188550 (source b850280). Numerical limitations remain as recorded in docs/VALIDATION.md.
