"""Reproducible experiment manifests for SynthMarket runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping, Optional
from uuid import uuid4

from ..data.versioning import DatasetManifest


def environment_versions() -> dict[str, str]:
    """Capture dependency versions without importing heavy ML libraries."""

    result = {}
    for name in ("synthmarket", "numpy", "pandas", "scipy", "torch", "yfinance", "matplotlib", "pyarrow", "fastapi"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            continue
    return result


@dataclass(frozen=True)
class ExperimentManifest:
    """Portable metadata for reproducing and auditing an experiment."""

    experiment_id: str
    dataset_id: str
    dataset_version: str
    dataset_fingerprint: str
    model: str
    seed: int
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    python_version: str = field(default_factory=platform.python_version)
    platform: str = field(default_factory=platform.platform)
    git_commit: Optional[str] = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    environment: Mapping[str, str] = field(default_factory=environment_versions)

    @property
    def config_hash(self) -> str:
        """Identify the inputs/configuration, independent of run ID/time/environment."""

        payload = json.dumps(
            {
                "dataset_id": self.dataset_id,
                "dataset_version": self.dataset_version,
                "dataset_fingerprint": self.dataset_fingerprint,
                "model": self.model,
                "seed": self.seed,
                "parameters": dict(self.parameters),
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dataset(
        cls,
        manifest: DatasetManifest,
        *,
        model: str,
        seed: int,
        parameters: Optional[Mapping[str, Any]] = None,
        experiment_id: Optional[str] = None,
        git_commit: Optional[str] = None,
    ) -> ExperimentManifest:
        """Create a distinct run linked to a particular versioned dataset."""

        return cls(
            experiment_id=experiment_id or str(uuid4()),
            dataset_id=manifest.dataset_id,
            dataset_version=manifest.version,
            dataset_fingerprint=manifest.fingerprint,
            model=model,
            seed=seed,
            git_commit=git_commit if git_commit is not None else current_git_commit(),
            parameters=dict(parameters or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["parameters"] = dict(self.parameters)
        result["environment"] = dict(self.environment)
        result["config_hash"] = self.config_hash
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str, allow_nan=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentManifest:
        fields = dict(value)
        supplied_hash = fields.pop("config_hash", None)
        result = cls(**fields)
        if supplied_hash is not None and result.config_hash != supplied_hash:
            raise ValueError("Experiment configuration hash does not match its metadata.")
        return result


def current_git_commit() -> Optional[str]:
    """Resolve build metadata on CI/serverless or the Git SHA in a checkout."""

    for key in ("VERCEL_GIT_COMMIT_SHA", "GITHUB_SHA"):
        candidate = os.environ.get(key, "")
        if re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate):
            return candidate.lower()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True, timeout=2
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def seed_everything(seed: int, *, torch_enabled: bool = False) -> None:
    """Seed Python and NumPy global streams; optionally seed PyTorch as well.

    Model constructors using local generators should still receive the same seed.
    Seeding does not guarantee bitwise reproducibility across GPU operations,
    different devices or different library versions. Call before constructing
    models; this helper intentionally does not change global backend flags.
    """

    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    if torch_enabled:
        import torch

        torch.manual_seed(seed)
