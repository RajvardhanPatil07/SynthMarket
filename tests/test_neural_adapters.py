import numpy as np
import pandas as pd
import pytest

from synthmarket.models.neural import ConditionalDiffusionModel, KronosModel, WGANModel


def test_wgan_seed_training_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from synthmarket.models.wgan import WGANConfig
    from synthmarket.trainer import TrainingConfig, WGANTrainer

    config = WGANConfig(feature_dim=2, hidden_dim=4, noise_dim=3, num_layers=1, dropout=0)
    training = TrainingConfig(epochs=1, seed=19, device="cpu")
    first = WGANTrainer(config, training)
    second = WGANTrainer(config, training)
    for a, b in zip(first.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(a, b)
    data = np.random.default_rng(22).normal(size=(8, 2)).astype(np.float32)
    gan = WGANModel(config=config, seed=19, sequence_length=4, epochs=1, batch_size=5)
    with pytest.raises(RuntimeError):
        gan.generate(1, 4)
    gan.fit(data)
    paths = gan.generate(3, 6)
    assert paths.shape == (3, 6, 2)
    assert np.isfinite(paths).all()
    assert not np.allclose(paths[0], paths[1])
    restored = WGANModel.load(gan.save(tmp_path / "wgan.pt"))
    np.testing.assert_allclose(restored.generate(3, 6), paths)


def test_conditioned_diffusion_training_and_checkpoint(tmp_path):
    pytest.importorskip("torch")
    data = np.random.default_rng(42).normal(size=(24, 4, 2)).astype(np.float32)
    data[16:] *= 4
    model = ConditionalDiffusionModel(
        seed=7, sequence_length=4, diffusion_steps=4, epochs=2, hidden_dim=8, batch_size=8,
    ).fit(data)
    assert len(model.loss_history) == 2
    assert np.isfinite(model.loss_history).all()
    low = model.generate(5, 4, condition="low")
    high = model.generate(5, 4, condition="high")
    assert low.shape == high.shape == (5, 4, 2)
    assert np.isfinite(low).all() and np.isfinite(high).all()
    assert not np.allclose(low, high)  # Different conditioning, not a claim about realized volatility.
    assert not np.allclose(high[0], high[1])
    with pytest.raises(ValueError, match="fixed horizon"):
        model.generate(2, 7)
    restored = ConditionalDiffusionModel.load(model.save(tmp_path / "diffusion.pt"))
    np.testing.assert_allclose(restored.generate(5, 4, condition="high"), high, rtol=1e-6, atol=1e-6)


class _Predictor:
    def __init__(self):
        self.calls = []

    def predict(self, *, df, x_timestamp, y_timestamp, pred_len, sample_count, verbose):
        assert sample_count == 1  # The official predictor would average if greater than one.
        assert pred_len == len(y_timestamp)
        assert max(x_timestamp) < min(y_timestamp)
        self.calls.append((df, y_timestamp))
        return pd.DataFrame(
            np.full((pred_len, 5), len(self.calls)),
            columns=KronosModel.columns,
            index=y_timestamp,
        )


def _ohlcv():
    return pd.DataFrame(
        np.full((6, 5), 1.0),
        columns=KronosModel.columns,
        index=pd.date_range("2026-01-01", periods=6),
    )


def test_kronos_context_cutoff_and_individual_draws(tmp_path):
    predictor = _Predictor()
    config = {"predictor": predictor, "model_id": "kronos-test", "weights_revision": "abc123"}
    with pytest.raises(ValueError, match="cutoff"):
        KronosModel(**config).fit(_ohlcv(), test_start="2026-01-07")
    with pytest.raises(ValueError, match="overlaps"):
        KronosModel(pretraining_cutoff="2026-01-07", **config).fit(_ohlcv(), test_start="2026-01-07")
    model = KronosModel(pretraining_cutoff="2025-01-01", **config)
    with pytest.raises(ValueError, match="overlap"):
        model.fit(_ohlcv(), test_start="2026-01-06")
    model.fit(_ohlcv(), test_start="2026-01-07")
    dates = pd.bdate_range("2026-01-07", periods=3)
    paths = model.generate(3, 3, forecast_dates=dates)
    assert paths.shape == (3, 3, 5)
    assert len(predictor.calls) == 3
    np.testing.assert_array_equal(paths[:, 0, 0], [1, 2, 3])
    with pytest.raises(ValueError, match="Forecast must start"):
        model.generate(1, 3, forecast_dates=pd.date_range("2026-01-01", periods=3))
    saved = model.save(tmp_path / "kronos-context.json")
    with pytest.raises(ValueError, match="matching"):
        KronosModel.load(saved, predictor=predictor)
    loaded = KronosModel.load(saved, **config)
    assert loaded.generate(1, 3).shape == (1, 3, 5)
