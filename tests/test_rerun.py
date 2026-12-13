"""Optional Rerun recording. Skipped when rerun-sdk is not installed."""
import numpy as np
import pytest

from yugam import rerun_export

pytest.importorskip("rerun")


def test_export_small_recording(tmp_path):
    frames = {"front": [np.zeros((48, 64, 3), np.uint8) + i for i in range(6)]}
    out = rerun_export.export(str(tmp_path / "x.rrd"), frames, [(0, "[A] look"), (3, "[B] got it"), (9, "late")],
                              [(2, ["red_part: on conveyor"])])
    assert (tmp_path / "x.rrd").stat().st_size > 1000 and out.endswith("x.rrd")


def test_team_run_saves_rrd(tmp_path):
    from yugam.config import Settings
    from yugam.harness import CELL_TASK, build_team
    s = Settings()
    s.runs_dir = str(tmp_path)
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, settings=s, scene="cell", memory="off")
    assert h.run(CELL_TASK).success
    h.close(save_video=False, rerun=True)
    assert h.rerun_path and (tmp_path / h.rerun_path.split(str(tmp_path) + "/")[-1]).exists()
