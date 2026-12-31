from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from synthmarket.data.catalog import DatasetCatalog
from synthmarket.data.providers import snapshot_openbb_equity
from synthmarket.integrations.external import to_nautilus_bars, write_lean_daily_equity
from synthmarket.research import sample_market


def test_lean_daily_export(tmp_path):
    frame = sample_market().head(3)
    path = write_lean_daily_equity(frame, tmp_path, "SYNTH")
    assert path.relative_to(tmp_path).as_posix() == "equity/usa/daily/synth.zip"
    with ZipFile(path) as archive:
        rows = archive.read("synth.csv").decode().splitlines()
    assert rows[0].split(",")[0] == "20200101 00:00"
    assert int(rows[0].split(",")[1]) == round(frame.Open.iloc[0] * 10000)
    with pytest.raises(FileExistsError):
        write_lean_daily_equity(frame, tmp_path, "SYNTH")
    with pytest.raises(ValueError):
        write_lean_daily_equity(frame, tmp_path, "../bad")


def test_nautilus_requires_explicit_close_timestamps():
    with pytest.raises(ValueError, match="timezone-aware"):
        to_nautilus_bars(sample_market(), None, None)


def test_openbb_snapshot_uses_explicit_provider_and_provenance(tmp_path):
    observed = {}

    def historical(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(to_df=lambda: sample_market().rename(columns=str.lower))

    client = SimpleNamespace(equity=SimpleNamespace(price=SimpleNamespace(historical=historical)))
    catalog = DatasetCatalog(tmp_path)
    manifest = snapshot_openbb_equity(catalog, symbol="SYNTH", provider="fixture", start_date="2020-01-01",
                                      end_date="2022-01-01", license="test", adjustment="none",
                                      calendar="business days", client=client)
    assert observed["provider"] == "fixture"
    assert manifest.source == "OpenBB:fixture"
    assert len(catalog.load(manifest.dataset_id, manifest.version)) == 420
