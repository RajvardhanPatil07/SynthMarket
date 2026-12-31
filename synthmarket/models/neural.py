"""Optional neural models for research runs; no remote weights are fetched implicitly."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import ModelMetadata


def _windows(values: np.ndarray, sequence_length: int) -> np.ndarray:
    data = np.asarray(values, dtype=np.float32)
    if data.ndim == 2:
        if len(data) < sequence_length:
            raise ValueError("Not enough training rows for the requested sequence_length.")
        data = np.stack([data[i:i + sequence_length] for i in range(len(data) - sequence_length + 1)])
    if data.ndim != 3 or min(data.shape) < 1 or not np.isfinite(data).all():
        raise ValueError("Supply finite chronological (T,F) rows or (N,T,F) windows.")
    return data


def _dimensions(n_paths: int, length: int) -> None:
    if n_paths < 1 or length < 1:
        raise ValueError("n_paths and length must be positive.")


def _scale(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = windows.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    deviation = windows.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    deviation = np.where(deviation < 1e-8, 1.0, deviation).astype(np.float32)
    return (windows - mean) / deviation, mean, deviation


def _save_torch(path: str | Path, state: dict[str, Any]) -> Path:
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    return target


def _load_torch(path: str | Path) -> dict[str, Any]:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


class WGANModel:
    """Registry adapter around the original recurrent GAN, in unscaled feature units."""

    metadata = ModelMetadata(
        name="wgan-gp", family="wasserstein-gan", version="2",
        capabilities=("single_asset", "multi_asset", "sequence_generation", "fit", "checkpoint"),
    )

    def __init__(
        self, seed: int = 42, config: Any = None, epochs: int = 10,
        sequence_length: int = 32, batch_size: int = 64, device: str = "cpu",
    ) -> None:
        if min(epochs, sequence_length, batch_size) < 1:
            raise ValueError("Training dimensions must be positive.")
        self.seed, self.epochs, self.sequence_length, self.batch_size = seed, epochs, sequence_length, batch_size
        self.device = device
        self.config = config
        self.model: Any = None
        self.mean: Any = None
        self.deviation: Any = None
        self.history: Any = None

    def fit(self, windows: np.ndarray, **kwargs: Any) -> WGANModel:
        from ..trainer import TrainingConfig, WGANTrainer
        from .wgan import WGANConfig

        training, self.mean, self.deviation = _scale(_windows(windows, self.sequence_length))
        self.sequence_length = training.shape[1]
        config = self.config or WGANConfig(feature_dim=training.shape[2], hidden_dim=32, num_layers=1)
        trainer = WGANTrainer(
            config,
            TrainingConfig(
                seed=self.seed, epochs=self.epochs, batch_size=self.batch_size,
                device=self.device, drop_last=False, n_critic=2,
            ),
        )
        self.history = trainer.fit_windows(training)
        self.model, self.config = trainer.model, config
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        import torch

        _dimensions(n_paths, length)
        if self.model is None:
            raise RuntimeError("Fit or load the GAN before sampling.")
        # Local generator prevents sampling from disturbing other experiments' RNG.
        device = next(self.model.parameters()).device
        generator = torch.Generator().manual_seed(int(kwargs.get("seed", self.seed)))
        noise = torch.randn(n_paths, length, self.config.noise_dim, generator=generator).to(device)
        self.model.eval()
        with torch.no_grad():
            sample = self.model.generator(noise).cpu().numpy()
        return sample * self.deviation + self.mean

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted model.")
        return _save_torch(path, {
            "family": "wgan-gp", "seed": self.seed, "config": self.config.to_dict(),
            "sequence_length": self.sequence_length, "mean": self.mean.tolist(),
            "deviation": self.deviation.tolist(), "model": self.model.state_dict(),
        })

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> WGANModel:
        from ..trainer import resolve_device
        from .wgan import WGANConfig, WGANSequential

        state = _load_torch(path)
        if state["family"] != "wgan-gp":
            raise ValueError("Checkpoint is not a WGAN model.")
        config = WGANConfig.from_dict(state["config"])
        result = cls(seed=state["seed"], config=config, sequence_length=state["sequence_length"], **kwargs)
        result.model = WGANSequential(config).to(resolve_device(result.device))
        result.model.load_state_dict(state["model"])
        result.mean = np.asarray(state["mean"], dtype=np.float32)
        result.deviation = np.asarray(state["deviation"], dtype=np.float32)
        return result


class ConditionalDiffusionModel:
    """Small fixed-horizon conditional DDPM, trained on entire joint return windows.

    Regime labels are determined by training-window realized volatility in the selected
    return feature. They are soft conditioning, not guarantees of realized volatility.
    The model is deliberately small for research baselines, not pretrained Diffusion-TS.
    """

    metadata = ModelMetadata(
        name="conditional-diffusion", family="denoising-diffusion", version="1",
        capabilities=("multi_asset", "fixed_horizon", "regime_condition", "checkpoint"),
    )
    regimes = ("low", "normal", "high")

    def __init__(
        self, seed: int = 42, sequence_length: int = 32, epochs: int = 20,
        diffusion_steps: int = 30, device: str = "cpu", hidden_dim: int = 128,
        batch_size: int = 64, return_feature: int = 0,
    ) -> None:
        if min(sequence_length, epochs, hidden_dim, batch_size) < 1 or diffusion_steps < 2 or return_feature < 0:
            raise ValueError("Invalid diffusion training dimensions.")
        self.seed, self.sequence_length, self.epochs = seed, sequence_length, epochs
        self.diffusion_steps, self.device, self.hidden_dim = diffusion_steps, device, hidden_dim
        self.batch_size, self.return_feature = batch_size, return_feature
        self.model: Any = None
        self.mean: Any = None
        self.deviation: Any = None
        self.regime_probabilities: Any = None
        self.thresholds: Any = None
        self.feature_dim = 0
        self.loss_history: list[float] = []

    def _build(self) -> Any:
        from torch import nn

        width = self.sequence_length * self.feature_dim
        return nn.Sequential(
            nn.Linear(width + 4, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, width),
        ).to(self.device)

    def _schedule(self) -> tuple[Any, Any, Any]:
        import torch

        beta = torch.linspace(1e-4, 0.2, self.diffusion_steps, device=self.device)
        alpha = 1 - beta
        return beta, alpha, alpha.cumprod(0)

    def _predict(self, noisy: Any, timestep: Any, labels: Any) -> Any:
        import torch
        from torch.nn import functional as F

        one_hot = F.one_hot(labels, num_classes=3).to(noisy.dtype)
        time = timestep.reshape(-1, 1).to(noisy.dtype) / (self.diffusion_steps - 1)
        return self.model(torch.cat((noisy, time, one_hot), dim=1))

    def fit(self, windows: np.ndarray, **kwargs: Any) -> ConditionalDiffusionModel:
        import torch
        from torch.nn import functional as F

        from ..trainer import set_seed

        data = _windows(windows, self.sequence_length)
        if data.shape[1] < 2 or self.return_feature >= data.shape[2]:
            raise ValueError("Volatility conditioning needs at least two steps and a valid return_feature.")
        self.sequence_length, self.feature_dim = data.shape[1:]
        scaled, self.mean, self.deviation = _scale(data)
        volatility = data[:, :, self.return_feature].std(axis=1)
        self.thresholds = np.quantile(volatility, [1 / 3, 2 / 3])
        if self.thresholds[0] == self.thresholds[1]:
            # Identical-volatility windows should not arbitrarily receive extremes.
            labels = np.where(volatility < self.thresholds[0], 0, np.where(volatility > self.thresholds[1], 2, 1))
        else:
            labels = np.digitize(volatility, self.thresholds)
        self.regime_probabilities = np.bincount(labels, minlength=3) / len(labels)
        set_seed(self.seed)
        self.model = self._build()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        clean = torch.as_tensor(scaled.reshape(len(data), -1), device=self.device)
        condition = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        _, _, cumulative = self._schedule()
        self.loss_history = []
        self.model.train()
        for _ in range(self.epochs):
            losses = []
            for batch in torch.randperm(len(clean), device=self.device).split(self.batch_size):
                x = clean[batch]
                t = torch.randint(self.diffusion_steps, (len(batch),), device=self.device)
                noise = torch.randn_like(x)
                alpha_bar = cumulative[t, None]
                noisy = alpha_bar.sqrt() * x + (1 - alpha_bar).sqrt() * noise
                loss = F.mse_loss(self._predict(noisy, t, condition[batch]), noise)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            self.loss_history.append(float(np.mean(losses)))
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        import torch

        _dimensions(n_paths, length)
        if self.model is None:
            raise RuntimeError("Fit or load the diffusion model before sampling.")
        if length != self.sequence_length:
            raise ValueError(f"Diffusion checkpoint has fixed horizon {self.sequence_length}.")
        condition = kwargs.get("condition")
        seed = int(kwargs.get("seed", self.seed))
        rng = np.random.default_rng(seed)
        if condition is None:
            labels = rng.choice(3, n_paths, p=self.regime_probabilities)
        else:
            if condition not in self.regimes:
                raise ValueError("condition must be low, normal or high.")
            label = self.regimes.index(condition)
            if not self.regime_probabilities[label]:
                raise ValueError(f"Training data contained no {condition} regime windows.")
            labels = np.full(n_paths, label)
        condition_tensor = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        random = torch.Generator().manual_seed(seed)
        x = torch.randn(n_paths, length * self.feature_dim, generator=random).to(self.device)
        beta, alpha, cumulative = self._schedule()
        self.model.eval()
        with torch.no_grad():
            for step in reversed(range(self.diffusion_steps)):
                t = torch.full((n_paths,), step, device=self.device, dtype=torch.long)
                predicted_noise = self._predict(x, t, condition_tensor)
                mean = (x - beta[step] / (1 - cumulative[step]).sqrt() * predicted_noise) / alpha[step].sqrt()
                if step:
                    posterior_variance = beta[step] * (1 - cumulative[step - 1]) / (1 - cumulative[step])
                    x = mean + posterior_variance.sqrt() * torch.randn(
                        x.shape, generator=random,
                    ).to(self.device)
                else:
                    x = mean
            sample = x.cpu().numpy().reshape(n_paths, length, self.feature_dim)
        return sample * self.deviation + self.mean

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted diffusion model.")
        return _save_torch(path, {
            "family": "conditional-diffusion", "seed": self.seed, "sequence_length": self.sequence_length,
            "diffusion_steps": self.diffusion_steps, "hidden_dim": self.hidden_dim,
            "return_feature": self.return_feature, "feature_dim": self.feature_dim, "mean": self.mean.tolist(),
            "deviation": self.deviation.tolist(), "regime_probabilities": self.regime_probabilities.tolist(),
            "thresholds": self.thresholds.tolist(), "model": self.model.state_dict(),
        })

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> ConditionalDiffusionModel:
        state = _load_torch(path)
        if state["family"] != "conditional-diffusion":
            raise ValueError("Checkpoint is not a diffusion model.")
        keys = ("seed", "sequence_length", "diffusion_steps", "hidden_dim", "return_feature")
        result = cls(**{key: state[key] for key in keys}, **kwargs)
        result.feature_dim = state["feature_dim"]
        for key in ("mean", "deviation", "regime_probabilities", "thresholds"):
            setattr(result, key, np.asarray(state[key]))
        result.model = result._build()
        result.model.load_state_dict(state["model"])
        return result


def _timestamp(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("A valid timestamp is required.")
    return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp


class KronosModel:
    """Single-asset adapter for an explicitly supplied, pinned official Kronos predictor.

    Context and prediction arrays use OHLCV level units, not returns or scaled
    features. Caller is responsible for verified training-data cutoff provenance
    and for loading pinned official model/tokenizer weights outside SynthMarket.
    """

    metadata = ModelMetadata(
        name="kronos", family="pretrained-financial-transformer", version="1",
        capabilities=("single_asset", "ohlcv", "forecast_scenarios", "external_weights"),
    )
    columns = ("open", "high", "low", "close", "volume")

    def __init__(
        self, seed: int = 42, predictor: Any = None, pretraining_cutoff: Any = None,
        model_id: str | None = None, weights_revision: str | None = None,
    ) -> None:
        self.seed, self.predictor = seed, predictor
        self.pretraining_cutoff = _timestamp(pretraining_cutoff) if pretraining_cutoff is not None else None
        self.model_id, self.weights_revision = model_id, weights_revision
        self.context: pd.DataFrame | None = None
        self.test_start: pd.Timestamp | None = None
        self.train_end: pd.Timestamp | None = None

    def fit(
        self, windows: pd.DataFrame, *, test_start: Any, train_end: Any = None, **kwargs: Any,
    ) -> KronosModel:
        if self.predictor is None or not callable(getattr(self.predictor, "predict", None)):
            raise ValueError(
                "Supply an initialized official Kronos predictor; weights are not downloaded automatically."
            )
        if (
            not self.model_id or not self.weights_revision
            or self.weights_revision.lower() in {"main", "master", "latest"}
        ):
            raise ValueError("Supply a model identifier and pinned weights revision.")
        if self.pretraining_cutoff is None:
            raise ValueError("Verified pretraining cutoff is required; unknown cutoff is not out-of-sample evidence.")
        if not isinstance(windows, pd.DataFrame) or not isinstance(windows.index, pd.DatetimeIndex):
            raise ValueError("Kronos needs dated OHLCV training context as a DataFrame.")
        test_start = _timestamp(test_start)
        if self.pretraining_cutoff >= test_start:
            raise ValueError("Pretraining cutoff overlaps the held-out interval.")
        frame = windows.rename(columns=lambda name: str(name).lower()).copy()
        frame.index = pd.DatetimeIndex([_timestamp(value) for value in frame.index])
        if frame.empty or not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
            raise ValueError("Training context must have strictly increasing timestamps.")
        if frame.index[-1] >= test_start or (train_end is not None and frame.index[-1] > _timestamp(train_end)):
            raise ValueError("Kronos context must not overlap held-out dates or extend beyond train_end.")
        training_cutoff = _timestamp(train_end) if train_end is not None else frame.index[-1]
        if training_cutoff >= test_start:
            raise ValueError("train_end must be before held-out start.")
        if self.pretraining_cutoff > training_cutoff:
            raise ValueError("Pretraining cutoff must be no later than train_end; validation may otherwise leak.")
        if not set(self.columns).issubset(frame.columns):
            raise ValueError("Training context must include OHLCV columns.")
        context = frame.loc[:, list(self.columns)].astype(float)
        if context.columns.has_duplicates or not np.isfinite(context.to_numpy()).all():
            raise ValueError("Kronos needs finite OHLCV context and unique columns.")
        if (context[["open", "high", "low", "close"]] <= 0).any().any() or (context["volume"] < 0).any():
            raise ValueError("Kronos context needs positive prices and nonnegative volume.")
        self.context, self.test_start, self.train_end = context, test_start, training_cutoff
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        _dimensions(n_paths, length)
        if self.context is None or self.test_start is None:
            raise RuntimeError("Fit or load Kronos context before sampling.")
        forecast_dates = kwargs.get("forecast_dates")
        if forecast_dates is None:
            first = max(self.test_start, self.context.index[-1] + pd.offsets.BDay(1))
            dates = pd.bdate_range(start=first, periods=length)
        else:
            dates = pd.DatetimeIndex([_timestamp(value) for value in forecast_dates])
        if len(dates) != length or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("Forecast dates must be unique, increasing and match length.")
        if dates[0] < self.test_start or dates[0] <= self.context.index[-1]:
            raise ValueError("Forecast must start after training context and at or after held-out start.")
        seed = int(kwargs.get("seed", self.seed))
        from importlib import import_module

        try:
            torch = import_module("torch")
        except ImportError:
            torch = None
        sample = []
        # Kronos averages sample_count internally. Keep individual complete draws.
        # fork_rng preserves the application's torch random state across prediction.
        from contextlib import nullcontext

        devices = list(range(torch.cuda.device_count())) if torch is not None and torch.cuda.is_available() else []
        context = torch.random.fork_rng(devices=devices) if torch is not None else nullcontext()
        with context:
            if torch is not None:
                torch.manual_seed(seed)
            for _ in range(n_paths):
                frame = self.predictor.predict(
                    df=self.context.copy(),
                    x_timestamp=pd.Series(self.context.index),
                    y_timestamp=pd.Series(dates),
                    pred_len=length,
                    sample_count=1,
                    verbose=False,
                )
                values = frame.loc[:, list(self.columns)].to_numpy(dtype=float)
                if values.shape != (length, len(self.columns)) or not np.isfinite(values).all():
                    raise ValueError("Kronos predictor returned invalid or nonfinite path shape.")
                sample.append(values)
        return np.stack(sample)

    def save(self, path: str | Path) -> Path:
        if (
            self.context is None or self.test_start is None or self.pretraining_cutoff is None or self.train_end is None
        ):
            raise RuntimeError("Cannot save an unfitted model.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({
            "family": "kronos", "seed": self.seed, "pretraining_cutoff": self.pretraining_cutoff.isoformat(),
            "model_id": self.model_id, "weights_revision": self.weights_revision,
            "test_start": self.test_start.isoformat(), "train_end": self.train_end.isoformat(),
            "index": [x.isoformat() for x in self.context.index],
            "context": self.context.to_numpy().tolist(),
        }), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> KronosModel:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state["family"] != "kronos":
            raise ValueError("Checkpoint is not Kronos context.")
        # A caller must explicitly provide and identify a predictor matching the saved weights.
        if kwargs.pop("model_id", None) != state["model_id"] or kwargs.pop("weights_revision", None) != state[
            "weights_revision"
        ]:
            raise ValueError("Provide a predictor matching the saved model identifier and weights revision.")
        model = cls(
            seed=state["seed"], model_id=state["model_id"], weights_revision=state["weights_revision"],
            pretraining_cutoff=state["pretraining_cutoff"], **kwargs,
        )
        frame = pd.DataFrame(state["context"], columns=cls.columns, index=pd.to_datetime(state["index"]))
        return model.fit(frame, test_start=state["test_start"], train_end=state["train_end"])
