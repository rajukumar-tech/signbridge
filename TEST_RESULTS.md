# Fresh verification — 21 December 2026

| Check | Result |
|---|---|
| Backend `pytest -q` | 30 passed |
| `node --test demo/dataset.test.mjs` | 4 passed |
| [Public demo](https://signbridge-raju-demo.vercel.app) | Page loaded in browser |

The public demo has no accounts and does not upload camera video. Import validation rejects unsafe labels and oversized or malformed data; camera and tracking errors are surfaced in the UI. Camera permission, live gesture capture and recognition were not verified in the audit browser. Backend authentication is not deployed in this demo.
