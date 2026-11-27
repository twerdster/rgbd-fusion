# RGBD-Fusion reference: maintenance state

Read SKILL.md next, then README.md and docs/METHOD.md. This dedicated repository preserves provenance for the original CVPR 2015 release and hosts a new independent Python CPU reference under updated/. The protected MATLAB solver was not executed or decompiled. The unchanged upstream release has restrictive use/redistribution terms and is not mirrored; original/ contains a pinned manifest and optional verified local fetch tool. The fetched files remain ignored.

The update loads aligned NPZ or ordinary MAT/RGB input, validates calibration/masks/color and units, applies a bilateral baseline, fits first-order lighting, optionally estimates regularized materials, and refines depth with bounded sparse SciPy least squares. Its perspective normals, regularizers and solver are new choices. It is not a source port, paper benchmark reproduction, original-solver equivalence or the CVPR 2016 specular implementation.

Validation on 2026-11-27: installed Python 3.12 CPU package passed 48 parametrized software/numerical tests. Default own synthetic demo converged at 66 evaluations; error/units/configuration are recorded in docs/validation/. Five noise seeds on one analytic geometry improved RMSE over the bilateral baseline; one exhausted the 100-evaluation budget. Both original scenes ran only as stride 8 operational checks with explicit object masks and unspecified source units. Diffuse depth solves exhausted 100; piecewise depth solves converged but material LSQR exhausted 500. Both statuses remain visible. No photographic accuracy claim. See docs/VALIDATION.md for actual scope, counts and evidence.

CI installs/tests/runs the own synthetic demo on Ubuntu/Python 3.10+3.12 and macOS/Python 3.12; actual job results are on the workflow page. New code/test/generated example license is MIT with original terms separate. The package wheel/license/entry point were inspected; no restricted files are bundled. README is brief; setup, method, reports and actual-array visuals are under docs/.

Before every commit read and synchronize SUMMARY.md/SKILL.md. Keep commands generic, evidence free of private paths, and original code/data out of Git. No training, model/checkpoint downloads or infrastructure work is required or authorized by this workflow.

Verified publication: dedicated repository is public; installed-package tests and synthetic demo passed all three CI targets in run 46063188550 (source b850280). Numerical limitations remain as recorded in docs/VALIDATION.md.
