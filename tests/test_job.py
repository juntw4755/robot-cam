from pathlib import Path

import pytest

from robotcam.job import Job

EX = Path(__file__).resolve().parents[1] / "examples"


def test_example_step_job_end_to_end(tmp_path):
    pytest.importorskip("OCP")
    job = Job.load(EX / "dome_job.json")
    job.zmap_resolution = 1.0
    job.operations[2]["scallop"] = None
    job.operations[2]["stepover"] = 3.0
    files = job.run(tmp_path)
    bmin, bmax = job.mesh.bounds()
    assert bmax[2] == pytest.approx(60.0, abs=0.05)  # dome.step 높이 50 + 배치 z 10
    assert len(job.toolpaths) == 3
    assert all(not rp.unreachable for rp in job.robot_paths)
    assert (tmp_path / "RCMAIN.LS").exists() and len(files) >= 4
