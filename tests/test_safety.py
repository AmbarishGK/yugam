import numpy as np

from yugam.robot.kinematics import Kinematics
from yugam.robot.spec import make_preset
from yugam.safety.guard import Box, SafetyConfig, SafetyGuard


def guard(**kw):
    s = make_preset("arm6")
    return s, SafetyGuard(Kinematics(s), SafetyConfig(**kw))


def test_joint_limit_blocked():
    s, g = guard()
    q = s.home_q()
    q2 = q.copy()
    q2[0] = s.upper[0] + 0.1
    assert not g.check_path(q, q2).ok


def test_big_jump_blocked():
    s, g = guard(max_joint_jump_rad=0.5)
    q = s.home_q()
    q2 = q.copy()
    q2[0] += 1.0
    assert not g.check_path(q, q2).ok


def test_keep_out_zone_blocked():
    s, g = guard(keep_out=[Box("hand", (0.2, -0.3, 0.0), (0.6, 0.3, 0.5))])
    k = Kinematics(s)
    r = k.ik((0.4, 0.0, 0.1), approach=[0, 0, -1])
    v = g.check_path(s.home_q(), r.q)
    assert not v.ok and any("hand" in x for x in v.reasons)


def test_other_arm_blocked():
    s, g = guard()
    k = Kinematics(s)
    r = k.ik((0.4, 0.0, 0.15), approach=[0, 0, -1])
    pts = k.link_points(r.q)
    g.cfg.other_arms = [lambda: np.asarray(pts) + [0.0, 0.0, 0.0]]   # another arm right on top of ours
    assert g.check_config(r.q)   # returns the list of reasons; not empty means blocked
