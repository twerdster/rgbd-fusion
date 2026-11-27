"""Render actual numerical arrays, with synthetic/unknown-ground-truth labels."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def comparison_png(filename, frame, result, truth=None):
    try:
        font = ImageFont.load_default(size=15)
        title_font = ImageFont.load_default(size=19)
    except TypeError:
        font = title_font = ImageFont.load_default()
    mask = frame.mask
    depth_values = np.concatenate([frame.depth[mask], result["depth_refined"][mask]])
    lo, hi = np.percentile(depth_values, [1, 99])
    panels = [("Input linear intensity", frame.intensity, 0., 1.),
              (f"Input depth ({frame.depth_unit})", frame.depth, lo, hi),
              (f"Bilateral depth ({frame.depth_unit})", result["depth_bilateral"], lo, hi),
              (f"Refined depth ({frame.depth_unit})", result["depth_refined"], lo, hi)]
    if truth is not None:
        error = np.abs(result["depth_refined"]-truth)
        panels += [(f"Known synthetic depth ({frame.depth_unit})", truth, lo, hi),
                   (f"Refined absolute error ({frame.depth_unit})", error, 0., float(np.max(error[mask])))]
    else:
        panels += [("Estimated albedo (model-dependent)", result["albedo"], 0., 2.),
                   ("Predicted linear intensity", result["predicted_intensity"], 0., 1.)]
    canvas = Image.new("RGB", (1020, 690), "#f7f8fa")
    draw = ImageDraw.Draw(canvas)
    title = "Own synthetic diffuse fixture - new independent CPU reference" if truth is not None else "Supplied RGB-D input - no ground-truth accuracy result"
    draw.text((20, 14), title, fill="#182332", font=title_font)
    for index, (label, image, minimum, maximum) in enumerate(panels):
        x, y = 20+(index % 3)*335, 60+(index//3)*285
        draw.text((x, y), label, fill="#182332", font=font)
        a = np.clip((np.asarray(image)-minimum)/max(maximum-minimum, 1e-12), 0, 1)
        # Display-only false colour, shared depth limits; it does not change output arrays.
        color = np.stack([np.clip(1.5*a-.25, 0, 1), np.sin(np.pi*a)**2,
                          np.clip(1.2-1.5*a, 0, 1)], axis=-1)
        color[~mask] = .07
        tile = Image.fromarray(np.rint(color*255).astype(np.uint8))
        scale = min(310/tile.width, 220/tile.height)
        tile = tile.resize((max(1, round(tile.width*scale)), max(1, round(tile.height*scale))),
                           Image.Resampling.NEAREST)
        canvas.paste(tile, (x, y+27))
        draw.text((x, y+252), f"Display limits {minimum:.5g} to {maximum:.5g} (clipped)", fill="#455468", font=font)
    metrics = result["metrics"]
    if truth is not None:
        errors = metrics["synthetic_ground_truth"]
        line = "RMSE (m): input {:.5g} | bilateral {:.5g} | refined {:.5g}".format(
            errors["input"]["rmse"], errors["bilateral"]["rmse"], errors["refined"]["rmse"])
        draw.text((20, 640), line, fill="#182332", font=font)
    footer = ("Display colours only. Own synthetic data; no paper benchmark or protected solver comparison."
              if truth is not None else
              "Display colours only. No ground-truth accuracy or protected-solver comparison is established.")
    draw.text((20, 664), footer, fill="#455468", font=font)
    canvas.save(filename)
