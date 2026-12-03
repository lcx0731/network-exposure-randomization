import json
from pathlib import Path
import subprocess


def test_installed_cli_exact_results_and_artifacts(tmp_path):
    result = subprocess.run(["exposure-audit", "--output", str(tmp_path)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["assignments"] == 924
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["correct_mapping_ht"]["mean"]["exact"] == "3"
    assert report["assignment_only_difference_in_means"]["mean"]["exact"] == "9/11"
    assert report["omitted_chords_ht"]["mean"]["exact"] == "23/9"
    assert [b["treated"] for b in report["budget_sweep"] if b["supported"]] == [4, 5, 6, 7, 8]
    assert report["star_hub"]["population_contrast_rejected"] is True
    assert all(report["validation"].values())
    assert (tmp_path / "exposure_audit.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert {p.name for p in tmp_path.iterdir()} == {"metrics.json", "exposure_audit.png"}
