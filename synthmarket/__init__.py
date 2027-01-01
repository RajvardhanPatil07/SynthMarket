"""SynthMarket: reproducible synthetic financial time-series research tools."""

from .backtester import BacktestReport, PortfolioSpec, SMACrossoverConfig, run_portfolio_backtest, run_sma_crossover
from .data.catalog import DatasetCatalog
from .data.versioning import DatasetManifest, build_manifest, dataframe_fingerprint
from .evaluation import (
    UtilityComparison,
    classify_volatility_regimes,
    compare_tail_risk,
    expected_shortfall,
    maximum_drawdown,
    regime_report,
    tail_risk_report,
    transition_matrix,
    value_at_risk,
)
from .experiments.manifest import ExperimentManifest, current_git_commit, environment_versions, seed_everything
from .models import (
    BlockBootstrapModel,
    GaussianGarchModel,
    ModelMetadata,
    SyntheticModel,
    get_model,
    list_models,
    register_model,
)
from .strategies import StrategySpec, list_strategy_templates, make_strategy_spec
from .validation import OhlcValidationReport, TemporalSplit, chronological_split, validate_ohlcv

__version__ = "0.4.0"

# Keep the published imports compatible without loading PyTorch on hosted requests.
def __getattr__(name: str):
    from importlib import import_module

    neural = {
        "MultiAssetSyntheticMarketGenerator": "generator",
        "SyntheticMarketGenerator": "generator",
        "TrainingArtifact": "trainer",
        "TrainingConfig": "trainer",
        "TrainingHistory": "trainer",
        "WGANTrainer": "trainer",
    }
    if name in neural:
        return getattr(import_module(f".{neural[name]}", __name__), name)
    raise AttributeError(name)


__all__ = [
    "BacktestReport",
    "BlockBootstrapModel",
    "DatasetCatalog",
    "DatasetManifest",
    "ExperimentManifest",
    "GaussianGarchModel",
    "ModelMetadata",
    "MultiAssetSyntheticMarketGenerator",
    "OhlcValidationReport",
    "PortfolioSpec",
    "SMACrossoverConfig",
    "StrategySpec",
    "SyntheticModel",
    "SyntheticMarketGenerator",
    "TemporalSplit",
    "TrainingArtifact",
    "TrainingConfig",
    "TrainingHistory",
    "UtilityComparison",
    "WGANTrainer",
    "build_manifest",
    "chronological_split",
    "classify_volatility_regimes",
    "compare_tail_risk",
    "current_git_commit",
    "environment_versions",
    "dataframe_fingerprint",
    "expected_shortfall",
    "get_model",
    "list_models",
    "list_strategy_templates",
    "make_strategy_spec",
    "maximum_drawdown",
    "regime_report",
    "register_model",
    "run_portfolio_backtest",
    "run_sma_crossover",
    "seed_everything",
    "tail_risk_report",
    "transition_matrix",
    "validate_ohlcv",
    "value_at_risk",
]
