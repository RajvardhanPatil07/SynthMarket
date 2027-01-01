# Dataset catalog and experiment provenance

SynthMarket can retain the exact ordered table used for research, rather than
re-download a changing historical feed on every run. The catalog does not
provide financial-data rights or certify provenance. Record the source's actual
license/terms and adjustment policy; do not publish snapshots you cannot legally
redistribute. Date/time indexes should be sorted and validated against the
appropriate market calendar before model training.

```python
from synthmarket.data import DatasetCatalog
from synthmarket.experiments import ExperimentManifest, seed_everything

# Store on a durable, private filesystem (not a serverless instance's /tmp).
catalog = DatasetCatalog("artifacts/datasets")
manifest = catalog.save(
    bars,  # your actual chronological OHLCV DataFrame
    dataset_id="local-equity-sample",
    source="approved provider or local file",
    calendar="XNYS",  # caller-provided exchange calendar identifier
    adjustment="split and dividend adjusted",
    license="see provider terms; no redistribution",
    retrieved_at="2026-01-15T18:00:00+00:00",
    parameters={"interval": "1d", "symbol": "EXAMPLE"},
)
assert catalog.load(manifest.dataset_id, manifest.version).equals(bars)

seed_everything(42)  # use torch_enabled=True when building a neural model
run = ExperimentManifest.from_dataset(
    manifest,
    model="stationary-bootstrap",
    seed=42,
    parameters={"train_fraction": 0.6, "validation_fraction": 0.2, "horizon": 20},
)
print(run.to_json())
```

- `DatasetCatalog.save` derives a version from the ordered data and provenance
  unless you supply an explicit version. Existing versions cannot be silently
  overwritten. Re-saving identical data and metadata returns the original record.
  `catalog.list(dataset_id)` enumerates versions, and `catalog.manifest(...)` reads
  recorded metadata without loading the payload.
- By default, numerical/bool DataFrame columns and common single-level time or
  numeric indexes are stored in compressed NumPy NPZ files, without object
  deserialization. Optional `format="parquet"` requires `pyarrow` or
  `fastparquet`; install one separately for interoperability with Parquet
  readers such as DuckDB. Both formats are verified before publishing snapshots
  and when loading them. No mandatory dependencies were added.
- Manifest fields include exact data fingerprint, ordered column schema,
  pandas version, observation range and timezone, retrieval timestamp,
  source, market calendar, corporate-action adjustment, and license. Metadata
  describes what the caller actually supplied; the catalog does not check
  exchange rules, download data or validate licensing claims. Missing provenance
  remains unknown, not assumed. The `pandas-ordered-v2` fingerprint deliberately
  distinguishes reordered rows/columns. Cross-version pandas hash compatibility
  is not guaranteed; pin dependencies to reproduce old snapshots.
- `ExperimentManifest.config_hash` hashes only the dataset identity/fingerprint,
  model, seed, and parameters. Two runs with the same logical inputs share a
  configuration hash but use separate run IDs, creation times, git revisions,
  and installed package/runtime metadata. Record the raw train/validation/test
  boundaries, horizon and model parameters when constructing a manifest.
  `ExperimentManifest.from_dict` verifies a supplied configuration hash.
- `seed_everything` seeds Python, NumPy's global RNG and optionally PyTorch.
  Still pass the seed into model-local generators and initialize neural models
  after seeding. Dependency versions/devices and nondeterministic GPU kernels
  may prevent bitwise reproduction.
- The local catalog is a versioned directory, **not** a hosted durable database.
  Serverless deployments should use externally managed durable storage for any
  retained snapshots; do not present instance-local files as persistent.
