# RGBD-Fusion

[![CPU validation](https://github.com/twerdster/rgbd-fusion/actions/workflows/validate.yml/badge.svg)](https://github.com/twerdster/rgbd-fusion/actions/workflows/validate.yml)

This repository accompanies [RGBD-Fusion: Real-Time High Precision Depth
Recovery (CVPR 2015)](https://royorel.github.io/rgbd_fusion.html), by Roy Or-El,
Guy Rosman, Aaron Wetzler, Ron Kimmel and Alfred M. Bruckstein. The research
uses aligned image intensity and depth to recover surface detail.

## Original

The [original MATLAB demo](original/README.md) remains available from the
authors. Its numerical core is protected P-code; it has not been executed in
this validation. The archive's redistribution restrictions apply to the
original code and examples, which are not mirrored here.

## Updated

`updated/` contains a new Python CPU reference for calibrated, diffuse RGB-D
refinement. It loads aligned RGB/depth, estimates lighting, refines depth using
shading and depth constraints, and writes numerical results and a colored point
cloud. It is independently written work with different optimization choices,
not a source port or a validated reproduction of the protected solver.

![Synthetic diffuse-depth refinement with known lighting; errors measured in metres](docs/images/synthetic-demo.png)

The image shows generated data and actual outputs, with known lighting. It is
not a paper benchmark.

```sh
python -m venv .venv
# Activate the environment using your platform's usual command.
python -m pip install './updated[test]'
rgbd-reference demo --output artifacts/demo
python -m pytest updated/tests -q
```

See [usage](docs/USAGE.md), [method and limitations](docs/METHOD.md), and
[validation](docs/VALIDATION.md). The new implementation is MIT-licensed;
[original materials retain their own terms](NOTICE.md). The tests do not
establish the original paper's accuracy or real-time performance.
