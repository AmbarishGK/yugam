"""Policy hook (Track 2 style work): plug learned policies into the agent.

A Policy maps an observation to the next joint target. The agent can call
any registered policy through the run_policy tool, then check the result
with verify, so a VLA becomes one more tool the planner can use and
double check.

Built in:
  * "wave": a tiny scripted policy, only to show the interface works.
  * LeRobotPolicy: loads a LeRobot policy checkpoint (ACT, SmolVLA, pi0, ...).
    Untested here: LeRobot APIs move fast, so check the import paths
    against your installed version.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np


class Policy:
    name = "policy"
    hz = 10.0
    description = ""

    def reset(self, instruction: str = "") -> None:
        pass

    def act(self, obs: dict) -> Optional[np.ndarray]:
        """Return the next joint target (radians, dof) or None to stop."""
        raise NotImplementedError


class WavePolicy(Policy):
    name = "wave"
    description = "scripted demo: waves the wrist a few times"

    def reset(self, instruction=""):
        self.t = 0.0
        self.q0 = None

    def act(self, obs):
        if self.q0 is None:
            self.q0 = obs["joints"].copy()
        self.t += 1 / self.hz
        q = self.q0.copy()
        q[-1] = self.q0[-1] + 0.5 * np.sin(2 * np.pi * 0.5 * self.t)
        return q


class LeRobotPolicy(Policy):
    """Wrap a LeRobot pretrained policy. Untested template: adjust keys to your dataset."""

    def __init__(self, repo_id: str, image_keys=("observation.images.top",), device: str = "cuda"):
        self.name = f"lerobot:{repo_id}"
        self.description = f"LeRobot policy {repo_id}"
        self.repo_id = repo_id
        self.image_keys = image_keys
        self.device = device
        self._policy = None

    def _load(self):
        import torch  # noqa: F401
        from lerobot.policies.factory import get_policy_class  # LeRobot >= 0.4 layout
        from lerobot.configs.policies import PreTrainedConfig
        cfg = PreTrainedConfig.from_pretrained(self.repo_id)
        self._policy = get_policy_class(cfg.type).from_pretrained(self.repo_id).to(self.device).eval()

    def reset(self, instruction=""):
        if self._policy is None:
            self._load()
        self._policy.reset()
        self.instruction = instruction

    def act(self, obs):
        import torch
        batch = {"observation.state": torch.tensor(obs["joints"], dtype=torch.float32)[None].to(self.device),
                 "task": [self.instruction]}
        for k, img in zip(self.image_keys, obs.get("images", [])):
            batch[k] = torch.tensor(img).permute(2, 0, 1)[None].float().div(255).to(self.device)
        with torch.inference_mode():
            a = self._policy.select_action(batch)
        return a[0].cpu().numpy()[: len(obs["joints"])]


class PolicyRegistry:
    def __init__(self):
        self._p: dict[str, Policy] = {}

    def add(self, p: Policy):
        self._p[p.name] = p

    def names(self):
        return list(self._p)

    def describe(self) -> str:
        return "; ".join(f"{n}: {p.description}" for n, p in self._p.items())

    def run(self, name: str, robot, instruction: str = "", seconds: float = 5.0,
            camera: Optional[str] = None, on_step: Optional[Callable] = None) -> dict:
        if name not in self._p:
            return {"ok": False, "message": f"unknown policy {name}; have {self.names()}"}
        p = self._p[name]
        p.reset(instruction)
        steps, blocked = 0, []
        t_end = time.time() + 600  # wall clock guard
        n_steps = int(seconds * p.hz)
        for _ in range(n_steps):
            obs = {"joints": robot.joints(), "instruction": instruction}
            if camera:
                obs["images"] = [robot.backend.read_camera(camera).rgb]
            q = p.act(obs)
            if q is None or time.time() > t_end:
                break
            r = robot.move_joints(np.asarray(q, float))  # still goes through the safety guard
            if not r.ok:
                blocked = r.reasons
                break
            steps += 1
            if on_step:
                on_step(steps, q)
        return {"ok": not blocked, "policy": name, "steps": steps,
                "message": "policy finished" if not blocked else "policy stopped by safety guard",
                "reasons": blocked, "state": robot.state()}


def default_policies() -> PolicyRegistry:
    reg = PolicyRegistry()
    reg.add(WavePolicy())
    return reg
