import numpy as np
import pytest

from yugam.robot.kinematics import Kinematics
from yugam.robot.spec import PRESETS, ArmSpec, make_preset


@pytest.mark.parametrize("name", [p for p in PRESETS if p != "so101"])
def test_ik_reaches_table_points(name):
    k = Kinematics(make_preset(name))
    for t in [(0.35, 0.1, 0.03), (0.3, -0.2, 0.15)]:
        r = k.ik(t, approach=[0, 0, -1])
        assert r.success, (name, t, r.pos_err)
        assert np.linalg.norm(k.tcp(r.q) - t) < 3e-3


def test_ik_stays_inside_limits():
    s = make_preset("arm7")
    r = Kinematics(s).ik((0.4, 0.2, 0.1), approach=[0, 0, -1])
    assert np.all(r.q >= s.lower) and np.all(r.q <= s.upper)


def test_urdf_round_trip(tmp_path):
    s = make_preset("arm6")
    p = tmp_path / "a.urdf"
    p.write_text(s.to_urdf())
    s2 = ArmSpec.from_urdf(str(p))   # the tool is a fixed joint in the URDF
    q = np.radians([10, 20, 30, 40, 50, 60])
    assert np.allclose(Kinematics(s).tcp(q), Kinematics(s2).tcp(q), atol=1e-6)


def test_placed_arm_world_frame():
    s = make_preset("arm6").placed((0.75, 0, 0), np.pi, "B")
    k = Kinematics(s)
    r = k.ik((0.4, 0.0, 0.1), approach=[0, 0, -1])
    assert r.success
