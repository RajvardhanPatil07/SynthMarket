"""Dependency-light statistical baseline models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

from .base import ModelMetadata


def _as_windows(windows: np.ndarray) -> np.ndarray:
    array = np.asarray(windows, dtype=float)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3:
        raise ValueError("windows must have shape (n_windows, sequence_length, n_features).")
    if not all(array.shape):
        raise ValueError("windows must not be empty.")
    if not np.isfinite(array).all():
        raise ValueError("windows must contain only finite values.")
    return array


class BlockBootstrapModel:
    """Resample contiguous blocks while preserving cross-feature dependence."""

    metadata = ModelMetadata(
        name="block-bootstrap",
        version="1",
        family="statistical-baseline",
        capabilities=("single_asset", "multi_asset", "sequence_generation", "cpu_only"),
    )

    def __init__(self, block_length: Optional[int] = None, seed: Optional[int] = None) -> None:
        if block_length is not None and block_length <= 0:
            raise ValueError("block_length must be positive.")
        self.block_length = block_length
        self.seed = seed
        self._windows: Optional[np.ndarray] = None

    def fit(self, windows: np.ndarray, **kwargs: Any) -> "BlockBootstrapModel":
        array = _as_windows(windows)
        if array.shape[0] * array.shape[1] < 2:
            raise ValueError("At least two observations are required to fit the bootstrap.")
        # Retain path boundaries; the end of one supplied window is not followed
        # chronologically by the start of another, especially for overlapping windows.
        self._windows = array.copy()
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        if self._windows is None:
            raise RuntimeError("Call fit() before generate().")
        _validate_generation(n_paths, length)
        rng = np.random.default_rng(kwargs.get("seed", self.seed))
        windows = self._windows
        n_windows, window_length, n_features = windows.shape
        block = self.block_length or max(1, int(round(float(np.sqrt(length)))))
        block = min(block, window_length)
        paths = np.empty((n_paths, length, n_features), dtype=float)
        for path_index in range(n_paths):
            remaining = length
            while remaining > 0:
                window = int(rng.integers(n_windows))
                start = int(rng.integers(0, window_length - block + 1))
                take = min(block, remaining)
                offset = length - remaining
                paths[path_index, offset : offset + take] = windows[window, start : start + take]
                remaining -= take
        return paths

    def save(self, path: str | Path) -> Path:
        if self._windows is None:
            raise RuntimeError("Call fit() before save().")
        target = _checkpoint(path, ".npz")
        block_length = -1 if self.block_length is None else int(self.block_length)
        np.savez_compressed(
            target, windows=self._windows, block_length=np.asarray(block_length), seed=json.dumps(self.seed)
        )
        return target

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "BlockBootstrapModel":
        with np.load(Path(path), allow_pickle=False) as payload:
            block_length = int(payload["block_length"])
            seed = json.loads(str(payload["seed"])) if "seed" in payload else None
            model = cls(block_length=None if block_length < 0 else block_length, seed=seed)
            # Version 1 checkpoints contained one flattened row matrix.
            rows = payload["windows"] if "windows" in payload else payload["rows"]
            model.fit(rows)
        return model


class StationaryBootstrapModel(BlockBootstrapModel):
    """Stationary bootstrap with geometrically distributed block lengths.

    Each restart draws an observed multivariate row uniformly. Circular
    continuation wraps only inside the selected training sequence, never into
    another supplied sequence. Fit chronological, non-overlapping rows when
    possible to avoid duplicate observations from overlapping windows.
    """

    metadata = ModelMetadata(
        name="stationary-bootstrap",
        version="1",
        family="statistical-baseline",
        capabilities=("single_asset", "multi_asset", "sequence_generation", "cpu_only", "variable_length_blocks"),
    )

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        if self._windows is None:
            raise RuntimeError("Call fit() before generate().")
        _validate_generation(n_paths, length)
        rng = np.random.default_rng(kwargs.get("seed", self.seed))
        windows = self._windows
        n_windows, window_length, n_features = windows.shape
        mean_block = self.block_length or max(1, int(round(float(np.sqrt(length)))))
        probability = 1.0 / mean_block
        paths = np.empty((n_paths, length, n_features), dtype=float)
        window = rng.integers(n_windows, size=n_paths)
        row = rng.integers(window_length, size=n_paths)
        for step in range(length):
            paths[:, step] = windows[window, row]
            restart = rng.random(n_paths) < probability
            count = int(restart.sum())
            row = (row + 1) % window_length
            window[restart] = rng.integers(n_windows, size=count)
            row[restart] = rng.integers(window_length, size=count)
        return paths


def _checkpoint(path: str | Path, suffix: str) -> Path:
    target = Path(path).with_suffix(suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _validate_generation(n_paths: int, length: int) -> None:
    if n_paths <= 0 or length <= 0:
        raise ValueError("n_paths and length must be positive.")


@dataclass(frozen=True)
class GarchParameters:
    mu: float
    omega: float
    alpha: float
    beta: float

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def _garch_negative_log_likelihood(
    residuals: np.ndarray,
    unconditional_variance: float,
    alpha: float,
    beta: float,
) -> float:
    omega = unconditional_variance * (1.0 - alpha - beta)
    if omega <= 0.0:
        return float("inf")
    variance = _conditional_variance(residuals, omega, alpha, beta, 0.0, unconditional_variance)
    return float(0.5 * np.sum(np.log(2.0 * np.pi) + np.log(variance) + residuals**2 / variance))


def _conditional_variance(
    residuals: np.ndarray, omega: float, alpha: float, beta: float, gamma: float, initial: float
) -> np.ndarray:
    """Recursion along the last (time) axis, resetting at each sequence boundary."""
    x = np.atleast_2d(residuals)
    innovation = (alpha + gamma * (x < 0)) * x**2
    inputs = np.empty_like(x)
    inputs[:, 0] = initial
    inputs[:, 1:] = omega + innovation[:, :-1]
    # The first input is the unconditional initial variance. Subsequent values
    # follow v[t] = omega + (alpha + gamma * I[e[t-1]<0])e[t-1]^2 + beta*v[t-1].
    return np.maximum(lfilter([1.0], [1.0, -beta], inputs, axis=-1), 1e-18)



class GaussianGarchModel:
    """Per-feature Gaussian GARCH(1,1) with variance-targeted grid MLE."""

    metadata = ModelMetadata(
        name="garch",
        version="1",
        family="statistical-baseline",
        capabilities=("single_asset", "sequence_generation", "volatility_clustering", "cpu_only"),
    )

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self._params: Optional[list[GarchParameters]] = None

    @property
    def parameters(self) -> Optional[list[GarchParameters]]:
        return None if self._params is None else list(self._params)

    def fit(self, windows: np.ndarray, **kwargs: Any) -> "GaussianGarchModel":
        array = _as_windows(windows)
        if array.shape[0] * array.shape[1] < 30:
            raise ValueError("At least 30 observations are required to fit GARCH(1,1).")
        self._params = [self._fit_series(array[:, :, index]) for index in range(array.shape[-1])]
        return self

    @staticmethod
    def _fit_series(values: np.ndarray) -> GarchParameters:
        mu = float(np.mean(values))
        residuals = np.asarray(values, dtype=float) - mu
        variance = float(np.var(residuals))
        if variance <= 0.0:
            return GarchParameters(mu=mu, omega=1e-12, alpha=0.0, beta=0.0)

        best_nll = float("inf")
        best_alpha = 0.05
        best_beta = 0.90
        alphas = np.linspace(0.01, 0.30, 12)
        betas = np.linspace(0.50, 0.98, 13)
        for _ in range(2):
            for alpha in alphas:
                for beta in betas:
                    if alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.999:
                        continue
                    nll = _garch_negative_log_likelihood(residuals, variance, float(alpha), float(beta))
                    if nll < best_nll:
                        best_nll = nll
                        best_alpha = float(alpha)
                        best_beta = float(beta)
            alphas = np.linspace(max(1e-4, best_alpha - 0.03), min(0.5, best_alpha + 0.03), 9)
            betas = np.linspace(max(0.0, best_beta - 0.05), min(0.998, best_beta + 0.05), 9)

        omega = variance * (1.0 - best_alpha - best_beta)
        return GarchParameters(mu=mu, omega=max(omega, 1e-12), alpha=best_alpha, beta=best_beta)

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        if self._params is None:
            raise RuntimeError("Call fit() before generate().")
        if n_paths <= 0 or length <= 0:
            raise ValueError("n_paths and length must be positive.")
        rng = np.random.default_rng(kwargs.get("seed", self.seed))
        paths = np.empty((n_paths, length, len(self._params)), dtype=float)
        for feature_index, params in enumerate(self._params):
            persistence = params.alpha + params.beta
            unconditional = params.omega / max(1e-12, 1.0 - persistence)
            variance = np.full(n_paths, max(unconditional, 1e-18), dtype=float)
            shocks = rng.standard_normal((n_paths, length))
            for step in range(length):
                draws = shocks[:, step] * np.sqrt(variance)
                paths[:, step, feature_index] = params.mu + draws
                variance = params.omega + params.alpha * draws**2 + params.beta * variance
        return paths

    def save(self, path: str | Path) -> Path:
        if self._params is None:
            raise RuntimeError("Call fit() before save().")
        target = Path(path)
        if target.suffix != ".json":
            target = target.with_suffix(".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"seed": self.seed, "features": [params.to_dict() for params in self._params]}
        target.write_text(json.dumps(payload, indent=2))
        return target

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "GaussianGarchModel":
        payload = json.loads(Path(path).read_text())
        model = cls(seed=payload.get("seed"))
        model._params = [GarchParameters(**entry) for entry in payload["features"]]
        return model


@dataclass(frozen=True)
class StudentGarchParameters(GarchParameters):
    """Asymmetric variance-targeted GARCH with standardized Student-t shocks."""

    gamma: float
    df: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta + 0.5 * self.gamma


def _fit_student_garch(values: np.ndarray, asymmetric: bool) -> tuple[StudentGarchParameters, np.ndarray]:
    mu = float(np.mean(values))
    residuals = values - mu
    scale = float(np.std(residuals))
    if scale <= 1e-15:
        return StudentGarchParameters(mu, 0.0, 0.0, 0.0, 0.0, 8.0), np.zeros_like(values)
    z = residuals / scale

    def unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
        alpha, beta, gamma, df = map(float, theta)
        return alpha, beta, gamma, df

    def loss(theta: np.ndarray) -> float:
        alpha, beta, gamma, df = unpack(theta)
        persistence = alpha + beta + gamma / 2
        if persistence >= 1.0:
            return 1e20
        variance = _conditional_variance(z, 1.0 - persistence, alpha, beta, gamma, 1.0)
        # Student-t innovations are standardized to have unit variance.
        constant = gammaln(df / 2) + 0.5 * np.log((df - 2) * np.pi) - gammaln((df + 1) / 2)
        return float(np.sum(constant + 0.5 * np.log(variance) + (df + 1) / 2 *
                            np.log1p(z**2 / ((df - 2) * variance))))

    bounds = [(0.0, 0.995), (0.0, 0.995), (0.0, 0.8 if asymmetric else 0.0), (3.0, 80.0)]
    initial = np.array([0.05, 0.88, 0.04 if asymmetric else 0.0, 8.0])
    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": lambda t: 0.995 - t[0] - t[1] - t[2] / 2}],
        options={"maxiter": 150, "ftol": 1e-7},
    )
    # Use an admissible starting point if numerical optimization fails to yield
    # a finite, stationary solution. Never publish non-stationary parameters.
    candidate = np.asarray(result.x)
    if (
        not np.isfinite(candidate).all()
        or candidate[0] + candidate[1] + candidate[2] / 2 > 0.995 + 1e-7
        or loss(candidate) > loss(initial)
    ):
        candidate = initial
    alpha, beta, gamma, df = unpack(candidate)
    omega = 1.0 - alpha - beta - gamma / 2
    variance = _conditional_variance(z, omega, alpha, beta, gamma, 1.0)
    params = StudentGarchParameters(mu, omega * scale**2, alpha, beta, gamma, df)
    return params, z / np.sqrt(variance)


def _residual_correlation(residuals: np.ndarray) -> np.ndarray:
    """Return a PSD correlation matrix, including degenerate feature columns."""
    rows = residuals.reshape(-1, residuals.shape[-1])
    centered = rows - np.mean(rows, axis=0)
    scale = np.linalg.norm(centered, axis=0)
    normalized = centered / np.where(scale > 1e-15, scale, 1.0)
    correlation = normalized.T @ normalized
    np.fill_diagonal(correlation, 1.0)
    values, vectors = np.linalg.eigh(correlation)
    matrix = (vectors * np.maximum(values, 1e-8)) @ vectors.T
    deviation = np.sqrt(np.diag(matrix))
    return matrix / np.outer(deviation, deviation)


class StudentTGarchModel:
    """Multivariate conditional heteroskedasticity with correlated heavy-tailed shocks.

    Each marginal is fitted by variance-targeted Student-t GARCH likelihood.
    The dependence matrix is estimated from standardized innovations. Simulation
    uses a common degrees of freedom (median marginal estimate) and a common
    chi-square scale per path/time, creating joint tail shocks. The correlation
    is constant conditional correlation, not DCC or a fitted dynamic copula.
    """

    metadata = ModelMetadata(
        name="student-t-garch",
        version="1",
        family="statistical-baseline",
        capabilities=("single_asset", "multi_asset", "sequence_generation", "heavy_tails",
                      "volatility_clustering", "correlated_innovations", "cpu_only"),
    )
    asymmetric = False

    def __init__(self, seed: Optional[int] = None) -> None:
        self.seed = seed
        self._params: Optional[list[StudentGarchParameters]] = None
        self._correlation: Optional[np.ndarray] = None
        self._df: Optional[float] = None

    @property
    def parameters(self) -> Optional[list[StudentGarchParameters]]:
        return None if self._params is None else list(self._params)

    @property
    def correlation(self) -> Optional[np.ndarray]:
        return None if self._correlation is None else self._correlation.copy()

    @property
    def degrees_of_freedom(self) -> Optional[float]:
        return self._df

    def fit(self, windows: np.ndarray, **kwargs: Any) -> "StudentTGarchModel":
        array = _as_windows(windows)
        if array.shape[0] * array.shape[1] < 30 or array.shape[1] < 2:
            raise ValueError("At least 30 observations and two consecutive steps are required to fit GARCH.")
        fitted = [_fit_student_garch(array[:, :, i], self.asymmetric) for i in range(array.shape[-1])]
        self._params = [params for params, _ in fitted]
        residuals = np.stack([resid for _, resid in fitted], axis=-1)
        self._correlation = _residual_correlation(residuals)
        self._df = float(np.median([params.df for params in self._params]))
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        if self._params is None or self._correlation is None or self._df is None:
            raise RuntimeError("Call fit() before generate().")
        _validate_generation(n_paths, length)
        rng = np.random.default_rng(kwargs.get("seed", self.seed))
        mu = np.asarray([params.mu for params in self._params])
        omega = np.asarray([params.omega for params in self._params])
        alpha = np.asarray([params.alpha for params in self._params])
        beta = np.asarray([params.beta for params in self._params])
        gamma = np.asarray([params.gamma for params in self._params])
        persistence = alpha + beta + gamma / 2
        variance = np.broadcast_to(omega / (1 - persistence), (n_paths, len(mu))).copy()
        paths = np.empty((n_paths, length, len(mu)), dtype=float)
        cholesky = np.linalg.cholesky(self._correlation)
        for step in range(length):
            normals = rng.standard_normal((n_paths, len(mu))) @ cholesky.T
            chi_square = rng.chisquare(self._df, size=(n_paths, 1))
            shocks = normals * np.sqrt((self._df - 2) / chi_square)
            draws = shocks * np.sqrt(variance)
            paths[:, step] = mu + draws
            variance = omega + (alpha + gamma * (draws < 0)) * draws**2 + beta * variance
        return paths

    def save(self, path: str | Path) -> Path:
        if self._params is None or self._correlation is None or self._df is None:
            raise RuntimeError("Call fit() before save().")
        target = _checkpoint(path, ".json")
        target.write_text(json.dumps({
            "model": self.metadata.name, "seed": self.seed, "df": self._df,
            "features": [params.to_dict() for params in self._params],
            "correlation": self._correlation.tolist(),
        }, indent=2))
        return target

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "StudentTGarchModel":
        payload = json.loads(Path(path).read_text())
        if payload["model"] != cls.metadata.name:
            raise ValueError(f"Expected {cls.metadata.name} checkpoint.")
        model = cls(seed=payload["seed"])
        model._params = [StudentGarchParameters(**params) for params in payload["features"]]
        model._df = float(payload["df"])
        model._correlation = np.asarray(payload["correlation"], dtype=float)
        return model


class GJRGarchModel(StudentTGarchModel):
    """Asymmetric GJR-GARCH with correlated Student-t innovations."""

    metadata = ModelMetadata(
        name="gjr-garch",
        version="1",
        family="statistical-baseline",
        capabilities=StudentTGarchModel.metadata.capabilities + ("leverage_effect",),
    )
    asymmetric = True


class RegimeSwitchingModel:
    """Empirical Markov regime switching based on observed multivariate shock size.

    Regimes are quantile bins of the RMS standardized feature magnitudes.
    Transitions are counted only inside each supplied sequence; whole observed
    rows are sampled conditional on the current regime to retain co-movement.
    Unlike a latent-state HMM, regime labels are observed, not inferred.
    """

    metadata = ModelMetadata(
        name="regime-switching",
        version="1",
        family="statistical-baseline",
        capabilities=("single_asset", "multi_asset", "sequence_generation", "volatility_regimes", "cpu_only"),
    )

    def __init__(self, n_regimes: int = 3, seed: Optional[int] = None) -> None:
        if n_regimes < 2:
            raise ValueError("n_regimes must be at least 2.")
        self.n_regimes = n_regimes
        self.seed = seed
        self._rows: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._transition: Optional[np.ndarray] = None
        self._initial: Optional[np.ndarray] = None

    @property
    def transition_probabilities(self) -> Optional[np.ndarray]:
        return None if self._transition is None else self._transition.copy()

    def fit(self, windows: np.ndarray, **kwargs: Any) -> "RegimeSwitchingModel":
        array = _as_windows(windows)
        rows = array.reshape(-1, array.shape[-1])
        if len(rows) < 2:
            raise ValueError("At least two observations are required to fit regimes.")
        centered = rows - rows.mean(axis=0)
        scale = rows.std(axis=0)
        standardized = centered / np.where(scale > 1e-15, scale, 1.0)
        magnitude = np.sqrt(np.mean(standardized**2, axis=-1))
        thresholds = np.unique(np.quantile(magnitude, np.arange(1, self.n_regimes) / self.n_regimes))
        raw_labels = np.searchsorted(thresholds, magnitude, side="right")
        _, inverse_labels = np.unique(np.asarray(raw_labels), return_inverse=True)
        labels = np.asarray(inverse_labels, dtype=np.intp).reshape(-1)
        states = int(labels.max()) + 1
        sequence_labels = labels.reshape(array.shape[:2])
        counts = np.zeros((states, states), dtype=float)
        np.add.at(counts, (sequence_labels[:, :-1].ravel(), sequence_labels[:, 1:].ravel()), 1)
        empty = counts.sum(axis=1) == 0
        counts[empty, empty] = 1.0
        self._transition = counts / counts.sum(axis=1, keepdims=True)
        self._initial = np.bincount(labels, minlength=states) / len(labels)
        self._rows, self._labels = rows.copy(), labels
        return self

    def generate(self, n_paths: int, length: int, **kwargs: Any) -> np.ndarray:
        if self._rows is None or self._labels is None or self._transition is None or self._initial is None:
            raise RuntimeError("Call fit() before generate().")
        _validate_generation(n_paths, length)
        rng = np.random.default_rng(kwargs.get("seed", self.seed))
        subsets = [self._rows[self._labels == i] for i in range(len(self._initial))]
        state = rng.choice(len(subsets), p=self._initial, size=n_paths)
        paths = np.empty((n_paths, length, self._rows.shape[-1]), dtype=float)
        for step in range(length):
            next_state = state.copy()
            for i, subset in enumerate(subsets):
                mask = state == i
                count = int(mask.sum())
                paths[mask, step] = subset[rng.integers(len(subset), size=count)]
                next_state[mask] = rng.choice(len(subsets), p=self._transition[i], size=count)
            state = next_state
        return paths

    def save(self, path: str | Path) -> Path:
        if self._rows is None:
            raise RuntimeError("Call fit() before save().")
        target = _checkpoint(path, ".npz")
        assert self._labels is not None and self._transition is not None and self._initial is not None
        np.savez_compressed(target, rows=self._rows, labels=self._labels,
                            transition=self._transition, initial=self._initial,
                            n_regimes=self.n_regimes, seed=json.dumps(self.seed))
        return target

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> "RegimeSwitchingModel":
        with np.load(Path(path), allow_pickle=False) as payload:
            model = cls(n_regimes=int(payload["n_regimes"]), seed=json.loads(str(payload["seed"])))
            model._rows = payload["rows"]
            model._labels = payload["labels"]
            model._transition = payload["transition"]
            model._initial = payload["initial"]
        return model
