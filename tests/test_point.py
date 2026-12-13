"""Point sub-goals: a vision model marks a pixel, depth turns it into a 3D target the arm can pick."""
import numpy as np

from yugam.harness import build
from yugam.perception.vlm import pick_by_description


def test_pick_by_description():
    objs = {"red_cube": [0.4, -0.08, 0.02], "green_cube": [0.27, 0.11, 0.02],
            "blue_tray": [0.24, 0.27, 0.0], "purple_tray": [0.24, -0.27, 0.0]}
    assert pick_by_description("the cube closest to the blue tray", objs) == "green_cube"
    assert pick_by_description("the cube farthest from the blue tray", objs) == "red_cube"
    assert pick_by_description("the red one", objs) == "red_cube"
    assert pick_by_description("the tray nearest the red cube", objs) == "purple_tray"
    assert pick_by_description("a cube", objs) is None          # two cubes: not sure, so no answer


def test_pick_object_by_relation_with_point_and_depth():
    h = build("arm6", seed=0, quiet=True, log=False, record=False, memory="off", vision="mock")
    truth = h.robot.backend.ground_truth_objects()
    r = h.tools.call("locate", {"description": "the cube closest to the blue tray"})
    assert r["ok"] and r["source"] == "vlm" and "pixel" in r
    nearest = min((n for n in truth if "cube" in n),
                  key=lambda n: np.linalg.norm(truth[n][:2] - truth["blue_tray"][:2]))
    assert np.linalg.norm(np.asarray(r["position_m"][:2]) - truth[nearest][:2]) < 0.01   # depth gives 3D
    assert h.tools.call("pick", {"object_name": "the cube closest to the blue tray"})["ok"]
    assert h.robot.backend.holding() == nearest
    assert h.tools.call("place", {"target": "purple_tray"})["ok"]
    assert h.tools.call("verify", {"object_name": nearest, "target": "purple_tray"})["success"]
    # plain names still use the color detector
    assert h.tools.call("locate", {"description": "red cube"})["source"] == "color detector"
    h.close(save_video=False)


def test_offline_planner_understands_a_description():
    from yugam.llm.mock import MockPlanner, parse_task
    assert parse_task("pick the cube closest to the blue tray and put it on the purple tray") == [
        ("pickplace", "the cube closest to the blue tray", "purple_tray")]
    h = build("arm6", seed=1, quiet=True, log=False, record=False, memory="off", vision="mock")
    res = h.run("pick the cube closest to the blue tray and put it on the purple tray", MockPlanner())
    assert res.verified_success is True
    h.close(save_video=False)
