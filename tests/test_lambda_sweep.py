import os
from pathlib import Path
import subprocess
import sys


def test_sweep_resumes_from_run_output_directories(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    output = tmp_path / "custom output"
    for relative in (
        "evaluation/eg_realsense/per_scene_raw.json",
        "predictions/eg_realsense_lambda_1/rerank_summary.json",
        "evaluation/eg_realsense_detector_baseline/per_scene_raw.json",
    ):
        marker = output / relative
        marker.parent.mkdir(parents=True)
        marker.touch()

    runner = tmp_path / "grare-dry-run"
    runner.write_text(
        f"#!{sys.executable}\nimport sys\nfrom grare.cli.run import main\n"
        "sys.argv.append('--dry-run')\nsys.exit(main())\n"
    )
    runner.chmod(0o755)
    env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "GRARE_RUN": str(runner),
        "GRARE_ASSET_WORKSPACE": "",
        "GRARE_OUTPUT_ROOT": str(output),
        "GRARE_DATA_ROOT": str(tmp_path / "features"),
        "GRASPNET_ROOT": str(tmp_path / "graspnet"),
        "GRARE_POINT_MAE_CKPT": str(tmp_path / "pmae.pt"),
        "GRARE_LAMBDA_CONFIGS": "eg_realsense",
        "GRARE_LAMBDAS": "0.80 1.0 0 0.25",
    }
    result = subprocess.run(
        ["bash", "scripts/run_lambda_sweep.sh"], cwd=repo, env=env,
        capture_output=True, text=True, check=True,
    )
    assert [line for line in result.stdout.splitlines() if line.startswith("[lambda]")] == [
        "[lambda] complete eg_realsense lambda=0.80",
        "[lambda] eval eg_realsense lambda=1.0",
        "[lambda] complete eg_realsense lambda=0",
        "[lambda] rerank eg_realsense lambda=0.25",
        "[lambda] eval eg_realsense lambda=0.25",
    ]
