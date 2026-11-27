import json
from PIL import Image
from rgbd_reference.cli import main


def test_demo_then_npz_cli_produces_transparent_files_and_budget_warning(tmp_path, capsys):
    demo = tmp_path/"demo"
    assert main(["demo", "--width", "24", "--height", "20", "--output", str(demo)]) == 0
    expected = {"input.npz", "truth.npz", "result.npz", "refined.ply", "metrics.json", "comparison.png"}
    assert expected <= {file.name for file in demo.iterdir()}
    with Image.open(demo/"comparison.png") as image:
        assert image.size == (1020, 690)
        # Resized panels occupy substantial image area, rather than tiny source thumbnails.
        assert image.getpixel((130, 200)) != (247, 248, 250)
    metrics = json.loads((demo/"metrics.json").read_text())
    assert metrics["synthetic_ground_truth"]["refined"]["unit"] == "m"
    result = tmp_path/"result"
    assert main(["refine", str(demo/"input.npz"), "--output", str(result), "--max-nfev", "1", "--preview"]) == 0
    captured = capsys.readouterr()
    assert "stopping condition" in captured.err
    assert json.loads((result/"metrics.json").read_text())["optimizer_success"] is False
