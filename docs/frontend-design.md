# SynthMarket Atlas

The hosted Quant Research Lab and local Neural Workbench use a shared light and dark palette with a blue action color, with self-hosted IBM Plex Sans, restrained semantic status colors, and compact native controls. The interface is a research tool, not a trading venue.

## Interaction design

- Hosted Model Arena, Scenario Studio, Strategy Stress Test, and Experiment Reports have distinct configuration and result surfaces. Result charts precede detailed tables; the table and downloadable JSON remain authoritative.
- The dataset preview depicts the deterministic 420-observation simulated fixture, normalized to its initial close, with chronological split boundaries. It is not shown for uploaded datasets. No decorative market chart represents live pricing.
- Model ranking uses mean held-out KS only, explicitly not a universal recommendation. Scenario bands are empirical quantiles, not forecasts. The reverse-stress curve shows a finite tested grid. Execution results describe independent hypothetical paths.
- Reports retain their actual source, dataset version, seed and run parameters even if inputs change. The current session retains completed reports and exports full JSON; there is no hosted persistence.
- The local neural workbench preserves its Data, Train, Generate, Strategy, Evaluate, Backtest, Projects and Compare tabs, run progress and output links. Local chart scales and legends display returned observations rather than fabricated values.
- Both themes use shared tokens; controls are keyboard-accessible, and layouts recombine on narrow screens. Chart inspection is available by pointer or arrow keys, with exact values available in tables or JSON.

## Chart inspection and accessibility

The split selector zooms the demo chart only. It never filters the data sent to the research engine. Close values use a common base of 100 at the first observation, while percentage change uses the first bar of the selected window. The displayed dates are simulated business dates.

Use left and right arrows for one bar, Page Up and Page Down for ten bars, or Home and End for the limits. Tap a research chart to keep a reading visible. Press Escape on a result chart to clear its selection. On small screens, Setup jumps to the active form. Horizontal comparison tables retain the model name or crash fraction while scrolling.

The server generates the preview through `GET /api/research/fixture`. The bundled SVG remains available if the request fails. Keep both representations in sync when modifying the generator.

## References and licenses

- [Tabler](https://github.com/tabler/tabler) dashboard patterns and [Tabler Icons](https://github.com/tabler/tabler-icons), specifically selected v3.35.0 MIT SVGs.
- [Grafana dashboard best practices](https://grafana.com/docs/grafana/latest/dashboards/build-dashboards/best-practices/) for organizing controls and meaningful data visualizations.
- [Mobbin finance dashboard examples](https://mobbin.com/explore/web/screens/finance-dashboard) for familiar navigation and panel structure.
- [IBM Plex](https://github.com/IBM/plex) Latin variable font, SIL OFL 1.1.

These references informed the original interface; the site does not copy a commercial dashboard or load any third-party frontend dependency at runtime. See LICENSES.md.

## Verification

Run `python -m pytest -p no:cacheprovider` and `node --check synthmarket/static/app.js` (optional syntax check only; no Node build step is needed). For browser QA use the hosted API and local server described in README. Exercise all four hosted operations, report export, changed-input provenance, keyboard navigation, the local run lifecycle, and both themes at desktop and narrow widths.
