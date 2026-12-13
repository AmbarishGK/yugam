"""Industrial cell scene: same physics as the cube scene, parts and a fixture by name."""
import pytest

from yugam.harness import CELL_TASK, build_team
from yugam.names import NameMap


def test_name_map_both_ways():
    m = NameMap({"red_cube": "red_part", "blue_tray": "fixture"})
    out = m.to_agent({"objects": ["red_cube@[0,0,0]"], "red_cube": 1, "msg": "red_cube on blue_tray"})
    assert out == {"objects": ["red_part@[0,0,0]"], "red_part": 1, "msg": "red_part on fixture"}
    assert m.to_sim("red_part") == "red_cube" and m.to_sim("red part") == "red_cube"
    assert m.to_sim("fixture") == "blue_tray" and m.to_sim("green_cube") == "green_cube"


@pytest.mark.parametrize("arms,seed", [(("arm6", "arm6"), 1), (("arm4", "arm7"), 3)])
def test_cell_handover(arms, seed):
    h = build_team(arms, seed=seed, quiet=True, log=False, record=False, scene="cell", memory="off")
    r = h.run(CELL_TASK)
    h.close(save_video=False)
    assert r.success is True


def test_cell_agents_see_part_names():
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, scene="cell", memory="off")
    seen = h.tools["A"].call("look", {})
    names = " ".join(seen["objects"]) if isinstance(seen["objects"][0], str) else \
        " ".join(o["name"] for o in seen["objects"])
    assert "red_part" in names and "fixture" in names and "red_cube" not in names
    assert "WORK CELL" in h.team({"A": None, "B": None}).agents["A"].system_prompt()
    h.close(save_video=False)
