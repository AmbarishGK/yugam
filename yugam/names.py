"""Names the agents see.

Inside, the sim and the color detector call things by color and shape ("red_cube",
"blue_tray"). A scene can give them names that fit the job, for example an industrial cell
uses "red_part" and "fixture". This layer sits around every tool: it turns the agent's names
into sim names on the way in, and sim names into agent names on the way out. Nothing else
needs to change, and the plain cube scene uses no names map at all.
"""
from __future__ import annotations

import re
from typing import Any


class NameMap:
    def __init__(self, names: dict[str, str]):
        self.out = dict(names)                         # sim -> agent
        self.back = {v: k for k, v in names.items()}   # agent -> sim
        self._re_out = self._pattern(self.out)
        self._re_back = self._pattern(self.back)

    @staticmethod
    def _pattern(m: dict):
        if not m:
            return None
        keys = sorted(m, key=len, reverse=True)
        return re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")

    def _sub(self, text: str, table: dict, rx) -> str:
        return rx.sub(lambda mt: table[mt.group(1)], text) if rx else text

    def _walk(self, x: Any, table: dict, rx) -> Any:
        if isinstance(x, str):
            return self._sub(x, table, rx)
        if isinstance(x, dict):
            return {(self._sub(k, table, rx) if isinstance(k, str) else k): self._walk(v, table, rx)
                    for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(self._walk(v, table, rx) for v in x)
        return x

    def to_agent(self, x: Any) -> Any:
        return self._walk(x, self.out, self._re_out)

    def to_sim(self, x: Any) -> Any:
        if isinstance(x, str):   # also accept loose names like "red part"
            x = self._sub(x.replace(" ", "_") if x.replace(" ", "_") in self.back else x, self.back, self._re_back)
            return x
        return self._walk(x, self.back, self._re_back)


NAME_ARGS = {"object_name", "target", "object", "name"}   # free text (messages, summaries) stays as written


def apply_names(reg, names: NameMap) -> None:
    """Wrap every tool in the registry so the agent only sees the scene's names."""
    for tool in reg.tools.values():
        fn = tool.fn

        def wrapped(*a, _fn=fn, **kw):
            res = _fn(*names.to_sim(list(a)), **{k: names.to_sim(v) if k in NAME_ARGS else v for k, v in kw.items()})
            if isinstance(res, dict) and callable(res.get("_wait")):
                poll = res["_wait"]

                def poll2(_p=poll):
                    got = _p()
                    return None if got is None else names.to_agent(got)
                return {**res, "_wait": poll2}
            return names.to_agent(res)
        tool.fn = wrapped
        tool.description = names.to_agent(tool.description)
