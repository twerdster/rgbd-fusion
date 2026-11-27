"""Small CPU command-line entry points with generic, non-private outputs."""

import argparse
from pathlib import Path
import sys
import numpy as np
from .io import load_npz, load_mat_frame, save_result
from .solver import RefinementConfig, refine
from .synthetic import fixture, error_metrics
from .preview import comparison_png


def common(parser):
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=["bilateral", "diffuse", "piecewise"], default="diffuse")
    parser.add_argument("--stride", type=int, default=1, help="Explicit nearest-pixel subsampling, with K rescaled")
    parser.add_argument("--max-nfev", type=int, default=100)
    parser.add_argument("--max-pixels", type=int, default=10000)
    parser.add_argument("--photometric-weight", type=float, default=1.)
    parser.add_argument("--depth-weight", type=float, default=1.)
    parser.add_argument("--smooth-weight", type=float, default=.03)
    parser.add_argument("--preview", action="store_true", help="Write a false-colour comparison PNG")


def parser():
    root = argparse.ArgumentParser(description="Independent diffuse RGB-D CPU reference, not the protected MATLAB solver")
    sub = root.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate and refine an own analytic synthetic fixture")
    common(demo)
    demo.add_argument("--width", type=int, default=48); demo.add_argument("--height", type=int, default=40)
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--lighting-source", choices=["known", "estimated"], default="known")
    npz = sub.add_parser("refine", help="Process an aligned NPZ with depth, rgb and K")
    npz.add_argument("input", type=Path); common(npz)
    npz.add_argument("--lighting", nargs=4, type=float, metavar=("LX", "LY", "LZ", "AMBIENT"))
    npz.add_argument("--color-space", choices=["srgb", "linear"])
    npz.add_argument("--depth-unit")
    mat = sub.add_parser("refine-mat", help="Process ordinary MAT depth/calibration and an aligned RGB image")
    common(mat)
    for name in ["depth", "color", "calibration"]:
        mat.add_argument("--"+name, type=Path, required=True)
    mat.add_argument("--mask", type=Path)
    mat.add_argument("--depth-key", default="z_im"); mat.add_argument("--intrinsic-key", default="K")
    mat.add_argument("--mask-key", default="mask"); mat.add_argument("--depth-scale", type=float, default=1.)
    mat.add_argument("--principal-point-origin", choices=["zero", "one"], default="zero")
    mat.add_argument("--color-space", choices=["srgb", "linear"], default="srgb")
    mat.add_argument("--depth-unit", default="unspecified input units")
    mat.add_argument("--lighting", nargs=4, type=float, metavar=("LX", "LY", "LZ", "AMBIENT"))
    return root


def main(argv=None):
    root = parser(); args = root.parse_args(argv)
    try:
        truth, lighting = None, None
        if args.command == "demo":
            frame, truth, known = fixture(args.width, args.height, args.seed)
            lighting = known if args.lighting_source == "known" else None
        elif args.command == "refine":
            frame = load_npz(args.input, color_space=args.color_space, depth_unit=args.depth_unit)
            lighting = args.lighting
        else:
            frame = load_mat_frame(args.depth, args.color, args.calibration, args.mask,
                                   depth_key=args.depth_key, intrinsic_key=args.intrinsic_key, mask_key=args.mask_key,
                                   color_space=args.color_space, depth_unit=args.depth_unit,
                                   depth_scale=args.depth_scale, principal_point_origin=args.principal_point_origin)
            lighting = args.lighting
        if args.stride != 1:
            frame = frame.subsample(args.stride)
            if truth is not None:
                truth = truth[::args.stride, ::args.stride]
        config = RefinementConfig(max_nfev=args.max_nfev, max_pixels=args.max_pixels,
                                   photometric_weight=args.photometric_weight,
                                   depth_weight=args.depth_weight, smooth_weight=args.smooth_weight)
        result = refine(frame, config, method=args.method, lighting=lighting)
        result["metrics"]["subsampling_stride"] = args.stride
        if truth is not None:
            result["metrics"]["synthetic_ground_truth"] = {
                "input": error_metrics(frame.depth, truth, frame.mask),
                "bilateral": error_metrics(result["depth_bilateral"], truth, frame.mask),
                "refined": error_metrics(result["depth_refined"], truth, frame.mask),
                "scope": "One own analytic diffuse scene with supplied or estimated first-order lighting, not a paper benchmark."}
            result["metrics"]["synthetic_seed"] = args.seed
            args.output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output/"input.npz", depth=frame.depth, rgb=frame.rgb, K=frame.K,
                                mask=frame.mask, color_space=frame.color_space, depth_unit=frame.depth_unit)
            np.savez_compressed(args.output/"truth.npz", depth_truth=truth, lighting=known)
        save_result(args.output, frame, result)
        if args.preview or args.command == "demo":
            comparison_png(args.output/"comparison.png", frame, result, truth)
        objective = result["metrics"]["objective_final"]
        print(f"Wrote result.npz, refined.ply and metrics.json; valid pixels={int(frame.mask.sum())}; objective={objective}")
        if result["metrics"].get("optimizer_success") is False:
            print("Note: iteration limit or another stopping condition was reached; inspect metrics.json.", file=sys.stderr)
        if result["metrics"].get("material_fit_success") is False:
            print("Note: a material LSQR fit did not converge; inspect material_fit in metrics.json.", file=sys.stderr)
        return 0
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        root.error(str(exc))
