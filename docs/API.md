# Telisik API contract (v1)

Telisik serves a small HTTP/JSON API. Other systems can call it to score text for AI
authorship. This document is the stable contract; the machine-readable schema is at
`GET /openapi.json` and an interactive console at `GET /docs`.

The API version is `1`. It is reported as `api_version` by `/api/info` and `/api/health`,
and only changes on a breaking change to the request or response shapes below.

## Base URL and transport

- Scheme: HTTP. Put it behind a reverse proxy for TLS if it leaves a trusted network.
- Live backend on nvda11-gpu: `http://10.100.21.22:8765` (reachable from the WireGuard
  subnet `10.100.21.0/24` only). See [DEPLOY-nvda11.md](DEPLOY-nvda11.md).
- Content type: `application/json` for request bodies, except `POST /api/check-file`, which is
  `multipart/form-data`.

## Authentication

If the server has `TELISIK_TOKEN` set, every endpoint under `/api/` needs a bearer token,
except the public `GET /api/info` and `GET /api/health`.

```
Authorization: Bearer <token>
```

A missing or wrong token returns `401 {"detail": "token salah atau tidak ada"}`.

## CORS

For browser clients on another origin, the operator sets `TELISIK_CORS` to a comma-separated
list of origins (or `*`). Server-to-server callers do not need CORS. Allowed methods: GET,
POST, DELETE, OPTIONS; allowed headers: `Authorization`, `Content-Type`.

## Errors

All errors return a JSON body `{"detail": "<message, Indonesian>"}` with an HTTP status:

| Status | When |
|---|---|
| 400 | text shorter than 50 words or longer than `TELISIK_MAX_WORDS`; unknown backend; unsupported file type |
| 401 | missing or wrong token |
| 404 | history id not found |
| 500 | server error; `{"detail": "GPU kehabisan memori; …"}` if the GPU ran out of memory |

## Data shapes

A **segment** (one scored window):

```json
{ "text": "…", "words": 142, "score": 0.74, "label": "ai_assisted", "raw": null }
```

- `score`: 0.0 (human) to 1.0 (AI), the detector's normalized score for the window.
- `label`: one of `human`, `ai_assisted`, `ai`.
- `raw`: detector-specific raw value (the ratio, for `binoculars`), or `null`.

A **result** (one document):

```json
{
  "backend": "editlens-v3",
  "backend_description": "DarrenJiaImbue/editlens-qwen3-4b-merged-v3 (EditLens recipe, …)",
  "window": "default",
  "words": 6652,
  "segments": [ /* segment objects */ ],
  "share": { "ai": 0.0, "ai_assisted": 74.4, "human": 25.6 },
  "mean_score": 0.31,
  "verdict": "Sebagian besar teks terdeteksi dibantu atau disunting AI",
  "seconds": 7.3,
  "id": 6,
  "title": "Quantum Machine Learning for…"
}
```

`share` holds the percentage of words under each label and always sums to about 100.

## Endpoints

### `GET /api/health`  (public)
Liveness probe. `{"status": "ok", "api_version": "1"}`.

### `GET /api/info`  (public)
```json
{ "name": "Telisik", "version": "0.2.0", "api_version": "1", "auth": true,
  "backends": ["editlens-v3"], "windows": ["default", "medium"] }
```

### `GET /api/backends`
Detectors whose weights are present on this machine, best first:
`{ "editlens-v3": "DarrenJiaImbue/editlens-qwen3-4b-merged-v3" }`.

### `POST /api/check`
Score pasted text. Body:

```json
{ "text": "…(≥ 50 words)…", "title": "optional", "backend": "editlens-v3", "window": "default" }
```

- `backend` optional; defaults to the best available.
- `window`: `default` (~300 words) or `medium` (~100 words).

Returns a **result**. The check is stored in history and gets an `id`.

```bash
curl -s http://10.100.21.22:8765/api/check \
  -H "Authorization: Bearer $TELISIK_TOKEN" -H "Content-Type: application/json" \
  -d '{"text":"…","window":"default"}'
```

### `POST /api/check-file`
Score an uploaded file (`multipart/form-data`). Fields: `file` (required; `.txt`, `.md`,
`.tex`, `.pdf`, `.docx`), `backend` (optional), `window` (optional). Returns a **result**.

```bash
curl -s http://10.100.21.22:8765/api/check-file \
  -H "Authorization: Bearer $TELISIK_TOKEN" \
  -F "file=@paper.pdf" --form-string window=default
```

### `GET /api/history`
Up to 200 past checks, newest first (summary rows):

```json
[ { "id": 6, "created": 1765872000.0, "title": "…", "backend": "editlens-v3",
    "window": "default", "words": 6652, "ai": 0.0, "assisted": 74.4, "human": 25.6,
    "ref_name": "Pangram 4.1", "ref_ai": 97.1 } ]
```

### `GET /api/history/{id}`
The stored **result** for one check, plus `ref_name` and `ref_ai`.

History keeps the **report only, not the document**: stored segments carry `score`, `label`
and `words` but no `text`, and the result has `"text_stored": false`. The live response from
`/api/check` and `/api/check-file` still includes segment `text` so a client can highlight it
immediately. To retain text in history (not recommended for a shared backend), set
`TELISIK_STORE_TEXT=1`.

### `POST /api/history/{id}/reference`
Attach an external reference score (e.g. from Pangram) for comparison.
Body `{ "ref_name": "Pangram", "ref_ai": 97.1 }`. Returns `{"ok": true}`.

### `DELETE /api/history/{id}`
Delete one history row. Returns `{"ok": true}`.

## Python example

```python
import requests
B = "http://10.100.21.22:8765"
H = {"Authorization": f"Bearer {TOKEN}"}
r = requests.post(f"{B}/api/check", headers=H,
                  json={"text": open("paper.txt").read(), "window": "default"}).json()
print(r["share"], r["verdict"])
```

## Notes for consumers

- One GPU job runs at a time; concurrent calls queue. A first call after idle loads the model
  and takes ~10 s longer.
- `share` depends on `window`; always record which window you used.
- A detector score is evidence, not proof. Do not use a single Telisik result to judge a
  person; see the README.
