# Telisik live backend on nvda11-gpu

The Telisik detector runs as a service on the workstation **nvda11-gpu** (RTX 3060 Ti 8 GB)
and is reachable over WireGuard. Other systems consume it through the HTTP API in
[API.md](API.md).

## Endpoint

| | |
|---|---|
| Base URL | `http://10.100.21.22:8765` |
| Reachable from | WireGuard subnet `10.100.21.0/24` (e.g. p14s) |
| Not reachable from | the LAN or the internet |
| Auth | bearer token required (`TELISIK_TOKEN`) |
| Detector | `editlens-v3` (Qwen3-4B, bf16 8 GB, streamed from CPU RAM with estafet) |

Quick check (no token needed):

```bash
curl http://10.100.21.22:8765/api/health
```

## Service

Runs as a systemd **user** service, so it survives logout (linger is on) and restarts on
failure, including when `wg0` is not up yet at boot.

| | |
|---|---|
| Unit | `~/.config/systemd/user/telisik.service` (example in `contrib/telisik.service`) |
| Config | `~/.config/telisik/telisik.env` (mode 600; holds `TELISIK_TOKEN`) |
| Start command | `telisik serve --host 10.100.21.22 --port 8765` |
| Working dir | `~/repos/telisik` |

```bash
systemctl --user status telisik      # state
systemctl --user restart telisik     # restart (e.g. after changing the token)
journalctl --user -u telisik -f      # logs (journal is not persistent here)
```

## Token

The token lives in `~/.config/telisik/telisik.env` and is not recorded in notes or git. To
read or rotate it, edit that file and restart the service. A client opens the UI at
`http://10.100.21.22:8765/#token=<token>`; the `#token=` fragment is consumed by the page and
not sent to the server.

## Resource behaviour

- One GPU job at a time; concurrent API calls queue (`_lock` in the server).
- The model is loaded on the first check and released after `TELISIK_IDLE_UNLOAD_MIN` minutes
  idle (default 15), so the GPU is free for other work between runs.
- A long document OOM is handled by halving the batch and retrying; `TELISIK_RESERVE_GB`
  (default 4) keeps VRAM free for activations.

## Firewall

A single ufw rule exposes the port to WireGuard only:

```
8765/tcp on wg0 ALLOW IN 10.100.21.0/24   # telisik web (wireguard only)
```

## Environment

Set in `~/.config/telisik/telisik.env`:

| Variable | Live value | Meaning |
|---|---|---|
| `TELISIK_TOKEN` | (secret) | bearer token for the API |
| `TELISIK_IDLE_UNLOAD_MIN` | 15 | release the model after N idle minutes |
| `TELISIK_CORS` | (unset) | set to origins, or `*`, to allow browser clients from other sites |
| `TELISIK_RESERVE_GB` | 4 | VRAM kept free for activations |

## To expose to more clients

- Another WireGuard peer: it can already reach `10.100.21.22:8765` with the token.
- A browser app on another origin: set `TELISIK_CORS` to that origin and restart.
- Outside WireGuard: put a TLS reverse proxy in front; do not open the port to the LAN or
  internet directly.
