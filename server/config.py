"""Settings come from environment variables or a local .env file, never from code."""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read_env_file(path: pathlib.Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


@dataclass
class Settings:
    public_host: str = "localhost"       # e.g. my-app.example.com, no https://
    auth_token: str = field(default="", repr=False)
    secret: str = field(default="", repr=False)
    admin_password: str = field(default="", repr=False)
    anthropic_key: str = field(default="", repr=False)
    model: str = "claude-opus-5-6"
    voice: str = ""                      # optional Conversation Relay voice id
    data_dir: pathlib.Path = ROOT / "data"
    port: int = 8080
    max_call_seconds: int = 240
    daily_minutes: int = 120
    calls_per_caller: int = 12
    concurrent_calls: int = 3
    clock: float = 1.0                   # tests shrink every wait with this

    @classmethod
    def load(cls) -> "Settings":
        e = {**read_env_file(ROOT / ".env"), **os.environ}
        s = cls(
            public_host=e.get("PUBLIC_HOST", "").replace("https://", "").strip("/"),
            auth_token=e.get("TWILIO_AUTH_TOKEN", ""), secret=e.get("APP_SECRET", ""),
            admin_password=e.get("ADMIN_PASSWORD", ""), anthropic_key=e.get("ANTHROPIC_API_KEY", ""),
            model=e.get("HOST_MODEL", cls.model), voice=e.get("HOST_VOICE", ""),
            data_dir=pathlib.Path(e.get("DATA_DIR", str(ROOT / "data"))), port=int(e.get("PORT", 8080)),
            max_call_seconds=int(e.get("MAX_CALL_SECONDS", 240)), daily_minutes=int(e.get("DAILY_MINUTES", 120)),
            calls_per_caller=int(e.get("CALLS_PER_CALLER", 12)), concurrent_calls=int(e.get("CONCURRENT_CALLS", 3)))
        s.check()
        return s

    def check(self) -> None:
        """Refuse to start half configured: an open webhook costs real money."""
        missing = [n for n, v in (("PUBLIC_HOST", self.public_host), ("TWILIO_AUTH_TOKEN", self.auth_token)) if not v]
        if len(self.secret) < 24:
            missing.append("APP_SECRET (at least 24 characters)")
        if len(self.admin_password) < 12:
            missing.append("ADMIN_PASSWORD (at least 12 characters)")
        if missing:
            raise SystemExit("Missing settings: " + ", ".join(missing) + ". See .env.example")
