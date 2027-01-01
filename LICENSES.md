# Third-Party and Data Licensing Notes

SynthMarket is released under the MIT License in `LICENSE`.

## Data

Market data fetched from external providers is **not** relicensed by SynthMarket. Users are responsible for complying with the terms, licenses, attribution requirements, redistribution limits, and commercial-use restrictions of the selected data provider.

The repository does not ship proprietary historical market datasets.

## Models and dependencies

Third-party Python packages retain their own licenses. Deployments should generate a dependency/software bill of materials and review the licenses of all optional providers before redistribution.

## Interface assets

- Selected [Tabler Icons](https://github.com/tabler/tabler-icons) v3.35.0 SVGs are included in the local sprite under their MIT license; see `synthmarket/static/assets/tabler-LICENSE.txt`. The sprite is self-hosted; no icon package is loaded at runtime.
- IBM Plex Sans (Latin variable font) is provided under the SIL Open Font License 1.1; see `synthmarket/static/assets/ibm-plex-OFL.txt`. The bundled font is self-hosted.
- The demo fixture visualization is generated from SynthMarket's deterministic `sample_market()` function; it is simulated, not sourced from market data.
- [Unslop Dashboard](https://github.com/yasirnoori/unslop-dashboard) by Yasir Ahmad Noori informed the Atlas spacing, color and table treatments. Its MIT notice is preserved in `synthmarket/static/assets/unslop-LICENSE.txt`.
