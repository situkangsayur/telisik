# Telisik

*Menelisik*: memeriksa dengan teliti sampai ke bagian kecilnya.

Telisik checks how much of a text was **generated** or **edited** by AI. It splits the text
into windows of whole sentences, scores every window, and reports the share of words that
reads as Human, AI-assisted or AI-generated, with each segment highlighted. Everything runs
on your own GPU, so the text never leaves your machine.

It runs as a **desktop app** (native window, private local server) or as a **web app**
(server for a team, with token access). Models larger than VRAM are streamed from CPU RAM
with [estafet](https://github.com/situkangsayur/estafet).

## Install

```bash
git clone https://github.com/situkangsayur/telisik.git && cd telisik
python -m venv .venv && . .venv/bin/activate
pip install -e ".[desktop]"
```

Needs Python 3.10+ and an NVIDIA GPU for the large detectors (CPU works for `desklib` only).
On Linux the desktop window uses WebKitGTK (`gir1.2-webkit2-4.1`); without it Telisik opens
in a Chrome/Chromium app window or the default browser.

## Use

```bash
telisik desktop                              # desktop app
telisik serve                                # web app on http://127.0.0.1:8765
telisik serve --host <lan-or-vpn-address>  # web app for a team; prints a token link
telisik check paper.pdf --window medium --segments    # terminal
telisik models                               # detectors available on this machine
telisik models --all                         # every known detector and whether it is downloaded
telisik pull editlens-v3                     # download a detector's weights from Hugging Face
```

Input: pasted text, or `.txt`, `.md`, `.tex`, `.pdf`, `.docx` files. Every check is kept in a
local history (`~/.local/share/telisik`, or `TELISIK_DATA`), and each entry can store an
external reference score (for example from Pangram) to compare against. The history keeps only the report (scores per segment), not the document text (set `TELISIK_STORE_TEXT=1` to keep text).

Window sizes: `default` is about 300 words, `medium` about 100 words. Shorter windows react
more to local editing; the share of flagged words can change a lot with the window size, so
always report which one was used.

## For other systems

Telisik exposes an HTTP/JSON API; other systems can consume it. See [docs/API.md](docs/API.md)
for the contract and [docs/DEPLOY-nvda11.md](docs/DEPLOY-nvda11.md) for the live backend.
An OpenAPI schema is at `/openapi.json` and an interactive console at `/docs`.

## Detectors

| Name | Model | Output | License of the weights |
|---|---|---|---|
| `editlens` | official EditLens checkpoint (Llama-3.2-3B + adapter), gated | regression score, thresholds 0.039 / 0.960 | CC BY-NC-SA 4.0 |
| `editlens-v3` | EditLens recipe on Qwen3-4B, 75k examples, 2026 generators | 4 buckets, label from argmax | CC BY-NC-SA 4.0 |
| `editlens-repro-4b` | EditLens reproduction on Qwen3-4B, 2.4k examples | 4 buckets, thresholds 1/6 and 5/6 | Apache-2.0 |
| `binoculars` | zero-shot ratio of two causal LMs (Falcon-7B / Falcon-7B-Instruct, streamed with estafet) | thresholds 0.8536 / 0.9015 on the raw ratio | Apache-2.0 |
| `desklib` | DeBERTa-v3 binary classifier | probability | see model card |

Telisik picks the best detector that is available. Download one with `telisik pull <name>`
(or `huggingface-cli download <model>`); for the gated official checkpoint, request access on
its model page and log in with `huggingface-cli login` first. `telisik models --all` lists
every known detector and whether its weights are present.

The CC BY-NC-SA detectors may not be used commercially. For commercial use, choose
`editlens-repro-4b` or a detector you train yourself.

## Loading and speed

`TELISIK_LOAD=auto` (default) keeps a model fully on the GPU when it fits, and streams it
from CPU RAM with estafet when it does not. `stream` always streams, `4bit` quantizes to NF4
on the GPU (smaller, but scores shift). All windows of a document are scored in batches
(`TELISIK_BATCH`, default 16), so a streamed model sends its weights over PCIe once per batch.

Measured on an RTX 3060 Ti (8 GB) with 46 GB RAM, `editlens-v3` in bf16 (8 GB, streamed),
on a 1,909-word text: 6 windows (default) in about 25 s and 17 windows (medium) in about
18 s, including model loading. `binoculars` streams two 7B models (28 GB of bf16 weights)
through the same 8 GB card: 6 windows in 6.5 s with 3.7 GB peak VRAM, after a 100 s load.

## Reading the result

A detector score is evidence, not proof. Detectors make mistakes, especially on formal
academic writing and on text by non-native English writers, and different detectors and
window sizes disagree on the same text. Do not use a Telisik result alone to judge a person.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TELISIK_LOAD` | `auto` | `auto`, `stream` or `4bit` |
| `TELISIK_BATCH` | `16` | windows per forward pass |
| `TELISIK_TOKEN` | none | require `Authorization: Bearer <token>` on the API |
| `TELISIK_DATA` | `~/.local/share/telisik` | history database |
| `TELISIK_MAX_WORDS` | `50000` | longest accepted text |
| `TELISIK_RESERVE_GB` | `4` | VRAM kept free for activations |
| `TELISIK_IDLE_UNLOAD_MIN` | `15` | release the model after this many idle minutes (0 = never) |
| `TELISIK_STORE_TEXT` | `0` | `1` keeps document text in history; default stores the report only |
| `TELISIK_QUANT` | `none` | `int8` stores streamed weights as int8 in RAM (estafet), fitting a ~2x larger model |
| `TELISIK_CORS` | (unset) | origins allowed for browser clients, or `*` |

## Development

```bash
pip install -e ".[test]"
pytest -q          # uses a dummy detector, no GPU needed
```

## References

1. B. Emi and M. Spero, "Technical Report on the Pangram AI-Generated Text Classifier," arXiv:2402.14873, 2024. https://arxiv.org/abs/2402.14873. Window-level classification, mirror prompts, hard-negative mining.
2. K. Thai, B. Emi, E. Masrour, and M. Iyyer, "EditLens: Quantifying the Extent of AI Editing in Text," ICLR 2026, arXiv:2510.03154. https://arxiv.org/abs/2510.03154. Edit-extent score, the Human / AI-assisted / AI-generated scheme, thresholds 0.039 and 0.960.
3. Pangram Labs, EditLens code and checkpoints: https://github.com/pangramlabs/EditLens, https://huggingface.co/pangram/editlens_Llama-3.2-3B, https://huggingface.co/pangram/editlens_roberta-large.
4. EditLens reproductions used as detectors: https://huggingface.co/DarrenJiaImbue/editlens-qwen3-4b-merged-v3, https://huggingface.co/reneeice/editlens-qwen3-4b-repro.
5. desklib, AI Text Detector v1.01: https://huggingface.co/desklib/ai-text-detector-v1.01.
6. A. Hans et al., "Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text," ICML 2024, arXiv:2401.12070.
7. G. Bao et al., "Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature," ICLR 2024, arXiv:2310.05130.
8. E. Mitchell et al., "DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature," ICML 2023, arXiv:2301.11305.
9. L. Dugan et al., "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors," ACL 2024, arXiv:2405.07940.
10. W. Liang, M. Yuksekgonul, Y. Mao, E. Wu, and J. Zou, "GPT detectors are biased against non-native English writers," *Patterns*, 2023, arXiv:2304.02819.
11. CASRAI, "NeurIPS 2026 Pangram AI detector desk-rejection controversy," https://casrai.org/news/neurips-2026-pangram-ai-detector-desk-rejection-controversy.
12. H. Karisma, estafet: layer streaming from CPU RAM with GPU compute, https://github.com/situkangsayur/estafet.

## License

Apache License 2.0 for the Telisik source code; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Commercial use of the code is allowed. Redistributions and derived works must keep the NOTICE
file, which names the project "Telisik", its author, and this repository. Detector weights
are not part of this repository and keep their own licenses (see Detectors).

## Run as a service (Linux)

```bash
mkdir -p ~/.config/telisik ~/.config/systemd/user
umask 077; echo "TELISIK_TOKEN=$(python3 -c 'import secrets;print(secrets.token_urlsafe(24))')" > ~/.config/telisik/telisik.env
cp contrib/telisik.service ~/.config/systemd/user/   # set --host to your LAN or VPN address
systemctl --user daemon-reload && systemctl --user enable --now telisik
loginctl enable-linger "$USER"                       # keep it running without a login session
```

The model is loaded on the first check and released after `TELISIK_IDLE_UNLOAD_MIN`
minutes without use (default 15; 0 keeps it loaded), so the GPU is free for other work.
