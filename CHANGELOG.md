# Changelog

All notable changes to SynthMarket are documented here. This project follows Keep a Changelog and Semantic Versioning.

## [0.4.0] - 2027-01-02

- Add validation-only rolling model selection and guarded final holdout evaluation.
- Add raw CSV quality diagnostics and immutable local research artifacts.
- Add weighted multi-asset risk attribution, DCC dependence and calibrated scenario bands.
- Add causal factor validation, independent market replay, and forecast-distribution scoring.
- Extend Atlas with six research tabs, a simulated portfolio fixture and explicit device-local report library.
- Keep the hosted API CPU-only and stateless; external weights and native engine jobs remain local-only.

## [0.3.0] - 2026-08-19

### Added

- Registered block-bootstrap and Gaussian GARCH(1,1) statistical baselines.
- CLI commands for listing models, generation, evaluation, chronological splitting, and OHLCV validation.
- Structural OHLCV validation with per-constraint counts.
- Baseline generation API endpoint.
- Determinism, persistence, leakage, CLI, and API tests.
- Baseline fidelity benchmark, contribution guide, changelog, and citation metadata.
- Coverage reporting and non-blocking mypy checks in CI.

### Changed

- Corrected WGAN-GP training to use `n_critic` fresh critic minibatches per generator update.
- Added separate generator and critic learning rates plus deterministic cuDNN behavior.
- Updated package metadata to version 0.3.0 and credited Rajvardhan Patil.

### Security

- Checkpoint loading attempts `weights_only=True` first; unsafe compatibility loading can be disabled.

## [0.2.0]

- Added a model protocol and registry, reproducible manifests, leakage-safe splits, tail/regime diagnostics, API scaffolding, and CI.

## [0.1.0]

- Initial recurrent WGAN-GP research pipeline.

## Unreleased

- Leakage-safe model arena; train-only dashboard scaling and held-out diagnostics.
- Stationary bootstrap, correlated Student-t/GJR-GARCH, empirical regime-switching.
- Local fitted WGAN, conditional DDPM and optional pinned Kronos adapters.
- Scenario and reverse stress research; causal execution, walk-forward and overfit diagnostics.
- Immutable data catalog, stable experiment configuration hashes, external export adapters.
- Stateless Vercel-compatible CPU research dashboard and downloadable reports.
