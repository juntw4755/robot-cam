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


def test_part_scale_and_auto_center():
    from robotcam.core.mesh import box_mesh

    job = Job.from_dict({"part_scale": 0.5, "auto_center": True, "part_placement": {"x": 100}})
    job.load_part(box_mesh(0, 0, 10, 200, 100, 410))
    bmin, bmax = job.mesh.bounds()
    assert list(bmax - bmin) == pytest.approx([100, 50, 200])
    assert list(bmin) == pytest.approx([-50, -25, 0])


def test_auto_avoid_removes_cutting_flips_and_verify_runs():
    pytest.importorskip("OCP")
    job = Job.load(EX / "dome_job.json")
    job.zmap_resolution = 1.0
    job.operations[2]["scallop"] = None
    job.operations[2]["stepover"] = 3.0
    job.load_part()
    job.generate_toolpaths()
    job.solve_robot(auto_avoid=True)
    assert all(not rp.unreachable and not rp.discontinuities() for rp in job.robot_paths)
    reports = job.verify(stock_res=2.0)
    assert len(reports) == 3 and not any(r.collisions for r in reports)
