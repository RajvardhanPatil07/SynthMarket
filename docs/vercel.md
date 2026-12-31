# Hosting SynthMarket on Vercel

This branch is deployment-ready in architecture, not a claim of a deployed or remotely verified service. Vercel runs the ASGI application in `app.py` using the FastAPI preset, Python 3.12 and the root `pyproject.toml`. The root serves the Quant Research Lab; static assets mount under `/static`.

## Deploy when approved

1. Import the GitHub repository into Vercel (root directory: repository root; framework: FastAPI).
2. Pick the desired branch after reviewing the PR. Automated deployments for the implementation branch are disabled in `vercel.json` to avoid an unsolicited preview while it is under review. Remove that branch rule when ready to deploy it, or deploy from an approved merged branch.
3. Leave the default dependency installation and build settings. No environment secrets or external API tokens are required for the built-in demo.
4. After deploying, open `/`, check `/health`, run Model Arena, Scenario Studio and Strategy Stress Test, and download a JSON report. Confirm errors are handled on invalid CSV.

Locally verify the same entrypoint:

```bash
pip install -e ".[api]"
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Runtime boundary

Vercel Functions are stateless and time/bundle limited. This deployment uses synchronous, bounded CPU research (no background threads, local SQLite database, persistent uploads, or heavy model downloads). The public API accepts only fixed statistical backends and declarative built-in strategies. It does not execute user code or fetch arbitrary URLs. Inputs are sent in each request; reports can be downloaded locally. Do not upload restricted or proprietary data to a public unauthenticated deployment. Add deployment protection or application-level authentication and abuse controls before a broader rollout.

The existing local dashboard remains available with `pip install -e ".[neural]"` and `synthmarket-web`. For cloud GPU training or durable shared reports, use a separately provisioned worker/store with authenticated job submission and explicit resource quotas; Vercel should serve the frontend and bounded API. No training worker, persistence service, external credentials, or live trading is silently provisioned.

Reference: [Vercel FastAPI guide](https://vercel.com/docs/frameworks/backend/fastapi) and [function limitations](https://vercel.com/docs/functions/limitations).
