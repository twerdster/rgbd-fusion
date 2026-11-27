# Independent RGB-D CPU reference

This Python package refines calibrated, aligned diffuse RGB-D input and exports
arrays, a colored point cloud and numerical diagnostics. It is new reference
work inspired by RGBD-Fusion (CVPR 2015), with perspective vertex normals and
a SciPy sparse depth solver. It contains no original MATLAB code or data and
is not a verified reproduction of the protected solver.

From the repository root, in an activated Python 3.10+ environment:

```sh
python -m pip install './updated[test]'
rgbd-reference demo --output artifacts/demo
python -m pytest updated/tests -q
```

The demo generates a diffuse surface with known geometry and lighting. Its
errors describe that synthetic example only. Use `rgbd-reference --help` for
NPZ/MAT inputs; `python -m rgbd_reference` exposes the same commands.

Read the [usage guide](https://github.com/twerdster/rgbd-fusion/blob/main/docs/USAGE.md),
[method and limitations](https://github.com/twerdster/rgbd-fusion/blob/main/docs/METHOD.md)
and [validation record](https://github.com/twerdster/rgbd-fusion/blob/main/docs/VALIDATION.md).
Shape, albedo and lighting are ambiguous; numerical progress does not prove
photographic accuracy. The new package is MIT-licensed. Original materials
retain their separate terms.
