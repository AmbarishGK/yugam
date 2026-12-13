"""Settings, read from environment variables and an optional .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # python-dotenv is optional
    load_dotenv = None

NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
# NVIDIA's hosted API. Used for Cosmos only when COSMOS_BASE_URL is not set.
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
COSMOS_MODEL = "nvidia/cosmos3-nano-reasoner"


def _load_env():
    if load_dotenv is None:
        return
    # look for .env in the current folder and in the repo root
    for p in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if p.exists():
            load_dotenv(p, override=False)
            break


@dataclass
class Settings:
    api_key: str = ""
    base_url: str = NEBIUS_BASE_URL
    planner_model: str = "Qwen/Qwen3.8-27B"
    vlm_model: str = "nvidia/Nemotron-3.5-Super-VL"
    temperature: float = 0.2
    max_tokens: int = 2048
    request_timeout: float = 90.0
    runs_dir: str = "runs"
    extra_headers: dict = field(default_factory=dict)
    # optional Cosmos 3 Reasoner vision backend (--vision cosmos). Off unless you ask for it.
    cosmos_base_url: str = ""
    cosmos_api_key: str = ""
    cosmos_model: str = COSMOS_MODEL

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def from_env() -> "Settings":
        _load_env()
        s = Settings()
        s.api_key = os.getenv("NEBIUS_API_KEY") or os.getenv("LLM_API_KEY") or ""
        s.base_url = os.getenv("NEBIUS_BASE_URL") or os.getenv("LLM_BASE_URL") or NEBIUS_BASE_URL
        s.planner_model = os.getenv("YUGAM_PLANNER_MODEL", s.planner_model)
        s.vlm_model = os.getenv("YUGAM_VLM_MODEL", s.vlm_model)
        s.temperature = float(os.getenv("YUGAM_TEMPERATURE", s.temperature))
        s.max_tokens = int(os.getenv("YUGAM_MAX_TOKENS", s.max_tokens))
        s.runs_dir = os.getenv("YUGAM_RUNS_DIR", s.runs_dir)
        s.cosmos_api_key = os.getenv("COSMOS_API_KEY") or os.getenv("NVIDIA_API_KEY") or ""
        s.cosmos_base_url = os.getenv("COSMOS_BASE_URL") or (NVIDIA_BASE_URL if s.cosmos_api_key else "")
        s.cosmos_model = os.getenv("COSMOS_MODEL", s.cosmos_model)
        return s
