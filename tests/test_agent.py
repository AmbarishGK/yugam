from yugam.harness import build, make_llm


def test_mock_pick_place_verified():
    h = build("arm6", seed=0, quiet=True, log=False, record=False)
    r = h.run("put the red cube on the blue tray", make_llm("mock", h.settings))
    h.close(save_video=False)
    assert r.finished and r.claimed_success and r.verified_success


def test_mock_stack_arm4():
    h = build("arm4", seed=2, quiet=True, log=False, record=False)
    r = h.run("stack the yellow cube on the green cube", make_llm("mock", h.settings))
    h.close(save_video=False)
    assert r.verified_success


def test_unknown_task_fails_cleanly():
    h = build("arm5", seed=0, quiet=True, log=False, record=False)
    r = h.run("make me a sandwich", make_llm("mock", h.settings))
    h.close(save_video=False)
    assert r.finished and r.claimed_success is False


def test_raw_joint_command_jump_is_blocked():
    h = build("arm6", seed=0, quiet=True, log=False, record=False)
    q = [170, 0, 0, 0, 0, 0]
    r = h.tools.call("move_joints", {"joints_deg": [x for x in q]})
    h.close(save_video=False)
    assert not r["ok"]
