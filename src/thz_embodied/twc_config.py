"""Parser for TWC QuaDriGa-style scenario configuration files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
from typing import Any, Iterable

_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*(?:%\s*(.*))?$")


@dataclass(frozen=True)
class TWCScenarioConfig:
    """Parameters parsed from a TWC scenario file.

    All key-value pairs are retained. Use get_float and require to access individual parameters."""

    name: str
    path: Path
    values: dict[str, Any]
    comments: dict[str, str]
    header: tuple[str, ...]
    valid_frequency_ghz: tuple[float, float] | None = None
    valid_distance_m: tuple[float, float] | None = None
    valid_bs_height_m: tuple[float, float] | None = None
    valid_mt_height_m: tuple[float, float] | None = None

    @property
    def is_los(self) -> bool:
        return "NLOS" not in self.name.upper()

    @property
    def is_nlos(self) -> bool:
        return "NLOS" in self.name.upper()

    def get_float(self, key: str, default: float | None = None) -> float:
        if key not in self.values:
            if default is None:
                raise KeyError(f"Missing required TWC key: {key}")
            return float(default)
        value = self.values[key]
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeError(f"TWC key {key!r} is not numeric: {value!r}")

    def get_int(self, key: str, default: int | None = None) -> int:
        return int(round(self.get_float(key, None if default is None else float(default))))

    def require(self, keys: Iterable[str]) -> None:
        missing = [key for key in keys if key not in self.values]
        if missing:
            raise KeyError(f"Missing TWC keys in {self.name}: {missing}")

    def summary(self) -> dict[str, Any]:
        keys = ["DS_mu", "DS_sigma", "KF_mu", "KF_sigma", "SF_sigma", "NumClusters", "NumSubPaths", "PL_A", "PL_B"]
        out: dict[str, Any] = {"name": self.name, "path": str(self.path)}
        for key in keys:
            if key in self.values:
                out[key] = self.values[key]
        out["valid_frequency_ghz"] = self.valid_frequency_ghz
        out["valid_distance_m"] = self.valid_distance_m
        out["valid_bs_height_m"] = self.valid_bs_height_m
        out["valid_mt_height_m"] = self.valid_mt_height_m
        return out


def parse_conf_file(path: str | Path) -> TWCScenarioConfig:
    """Parse a QuaDriGa .conf file with TWC scenario parameters."""

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return parse_conf_text(text, path)


def parse_conf_text(text: str, path: str | Path = "embedded.conf") -> TWCScenarioConfig:
    """Parse saved source contents without requiring the original filesystem."""
    path = Path(path)
    values: dict[str, Any] = {}
    comments: dict[str, str] = {}
    header: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("%"):
            header.append(stripped.lstrip("% "))
            continue
        match = _ASSIGN_RE.match(line)
        if not match:
            continue
        key, raw_value, comment = match.groups()
        values[key] = _parse_value(raw_value)
        if comment is not None:
            comments[key] = comment.strip()

    return TWCScenarioConfig(
        name=path.stem,
        path=path,
        values=values,
        comments=comments,
        header=tuple(header),
        valid_frequency_ghz=_parse_header_range(header, "frequency", "GHz"),
        valid_distance_m=_parse_header_range(header, "distance", "m"),
        valid_bs_height_m=_parse_header_range(header, "BS antenna height", "m"),
        valid_mt_height_m=_parse_header_range(header, "MT antenna height", "m"),
    )


def channel_from_conf(path, mode="los_plus_weak_nlos", max_nlos=3, power_cap=.25):
    """Embed the source text, filename and byte digest in the channel configuration."""
    from .twc_paths import TIME_MODEL
    path = Path(path)
    raw = path.read_bytes()
    result = {"model": "twc_python", "mode": mode, "max_nlos": max_nlos,
              "power_cap": power_cap, "time_model": TIME_MODEL,
              "source": {"name": path.name, "text": raw.decode("utf-8"),
                         "sha256": hashlib.sha256(raw).hexdigest()}}
    validate_channel(result)
    return result


def validate_channel(channel):
    """Validate the source and channel settings, including the declared frequency range."""
    import numpy as np
    from .twc_paths import TIME_MODEL
    keys={"model","mode","max_nlos","power_cap","time_model","source"}
    if not isinstance(channel,dict) or set(channel)!=keys or channel["model"]!="twc_python":
        raise ValueError("invalid statistical channel configuration")
    if channel["mode"] not in ("los_only","los_plus_weak_nlos") or channel["time_model"]!=TIME_MODEL:
        raise ValueError("unsupported statistical mode/time model")
    if type(channel["max_nlos"]) is not int or not 1 <= channel["max_nlos"] <= 3:
        raise ValueError("max_nlos must be in [1,3]")
    if isinstance(channel["power_cap"],bool) or not isinstance(channel["power_cap"],(int,float)) or not np.isfinite(channel["power_cap"]) or not 0 < channel["power_cap"] <= 1:
        raise ValueError("power_cap must be in (0,1]")
    source=channel["source"]
    if not isinstance(source,dict) or set(source)!={"name","text","sha256"}:
        raise ValueError("invalid TWC source descriptor")
    if not isinstance(source["name"],str) or not source["name"] or any(x in source["name"] for x in ("/","\\",":")):
        raise ValueError("source name must not include a filesystem path")
    if not isinstance(source["text"],str) or len(source["text"]) > 1_000_000:
        raise ValueError("source text invalid/oversize")
    if hashlib.sha256(source["text"].encode("utf-8")).hexdigest()!=source["sha256"]:
        raise ValueError("TWC source hash mismatch")
    cfg=parse_conf_text(source["text"],source["name"])
    if not cfg.is_los:
        raise ValueError("this model requires a LOS scenario configuration")
    required=["PL_A","PL_B","NumClusters","SF_sigma","DS_mu","DS_sigma","KF_mu","KF_sigma"]
    cfg.require(required)
    if any(not np.isfinite(cfg.get_float(key)) for key in required):
        raise ValueError("nonfinite TWC parameter")
    return cfg


def load_twc_configs(config_dir: str | Path, pattern: str = "TWC_*.conf") -> dict[str, TWCScenarioConfig]:
    """Load all TWC scenario configs in a directory."""

    config_dir = Path(config_dir)
    configs = [parse_conf_file(path) for path in sorted(config_dir.glob(pattern))]
    return {cfg.name: cfg for cfg in configs}


def _parse_value(raw: str) -> Any:
    raw = raw.strip().rstrip(";").strip()
    if not raw:
        return ""
    if raw.startswith("'") and raw.endswith("'"):
        return raw[1:-1]
    if raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1]

    tokens = raw.replace(",", " ").split()
    if len(tokens) > 1 and all(_is_number(tok) for tok in tokens):
        return [float(tok) for tok in tokens]
    if len(tokens) == 1 and _is_number(tokens[0]):
        value = float(tokens[0])
        return int(value) if value.is_integer() else value
    return raw


def _is_number(text: str) -> bool:
    return _NUM_RE.fullmatch(text.strip()) is not None


def _parse_header_range(header: Iterable[str], label: str, unit: str) -> tuple[float, float] | None:
    label_norm = label.lower()
    unit_norm = unit.lower()
    unsigned = r"(\d+(?:\.\d*)?|\.\d+)"
    explicit_range = re.compile(unsigned + r"\s*(?:to|-|–)\s*" + unsigned, re.IGNORECASE)
    for line in header:
        lower = line.lower()
        if label_norm not in lower or unit_norm not in lower:
            continue
        match = explicit_range.search(line)
        if match:
            return float(match.group(1)), float(match.group(2))
        nums = [float(x) for x in _NUM_RE.findall(line)]
        if len(nums) >= 2:
            return abs(nums[0]), abs(nums[1])
        if len(nums) == 1:
            return nums[0], nums[0]
    return None
