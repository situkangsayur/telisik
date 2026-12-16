"""Telisik detector: window-level scoring of how much of a text was generated or edited by AI.

Text is split into windows of whole sentences (about 300 or 100 words). Every window gets a
score in [0, 1] and one of three labels: human, ai_assisted, ai. The document result is the
share of words under each label, the same reading as the EditLens three-class scheme.

Models are loaded in one of three ways (env ``TELISIK_LOAD``):
  auto   : full bf16 on the GPU when it fits in free VRAM, otherwise streamed from CPU RAM
           with estafet (default)
  stream : always stream with estafet (weights in RAM, compute on the GPU)
  4bit   : NF4 quantization, fully on the GPU
All windows of a document are scored in batches, so a streamed model moves its weights over
PCIe once per batch.
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = int(os.environ.get("TELISIK_BATCH", 16))
RESERVE_GB = float(os.environ.get("TELISIK_RESERVE_GB", 4.0))  # VRAM left for activations
WINDOW_SIZES = {"default": 300, "medium": 100}

# --------------------------------------------------------------------------- segmentation
_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if para:
            out.extend(s for s in _SENT.split(para) if s)
            out.append("\n\n")
    return out[:-1] if out else out


def _join(parts: list[str]) -> str:
    return "".join(x if x == "\n\n" else x + " " for x in parts).strip()


def make_windows(text: str, target_words: int) -> list[str]:
    """Group whole sentences into windows of about ``target_words`` words."""
    wins: list[str] = []
    cur: list[str] = []
    n = 0
    for s in split_sentences(text):
        if s == "\n\n":
            if cur:
                cur.append(s)
            continue
        w = len(s.split())
        if cur and n + w > target_words * 1.25:
            wins.append(_join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
        if n >= target_words:
            wins.append(_join(cur))
            cur, n = [], 0
    if cur:
        tail = _join(cur)
        if wins and n < target_words * 0.4:
            wins[-1] = wins[-1] + " " + tail
        else:
            wins.append(tail)
    return [w for w in wins if w.strip()]


@dataclass
class Segment:
    text: str
    words: int
    score: float
    label: str  # human | ai_assisted | ai
    raw: float | None = None  # detector-specific raw value (e.g. the Binoculars ratio)


# --------------------------------------------------------------------------- loading
def _model_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def place(model: nn.Module, mode: str | None = None, resident: int | str = "auto") -> nn.Module:
    """Put a CPU-loaded bf16 model on the GPU, streaming it with estafet when it does not fit.

    ``resident`` is passed to estafet; backends that keep two models use 0 so that both fit.
    """
    mode = mode or os.environ.get("TELISIK_LOAD", "auto")
    quant = os.environ.get("TELISIK_QUANT", "none")  # none | int8; int8 fits a ~2x larger model
    if DEV != "cuda":
        return model.eval()
    free = torch.cuda.mem_get_info()[0]
    if mode == "auto" and quant == "none" and _model_bytes(model) < free - RESERVE_GB * 2**30:
        return model.to("cuda").eval()
    from estafet import stream_model

    return stream_model(model, "cuda", resident_layers=resident, reserve_gb=RESERVE_GB, quant=quant).eval()


def batched(fn, items: list, bs: int) -> list:
    """Run ``fn`` over ``items`` in batches of ``bs``; on CUDA OOM halve the batch and retry."""
    out: list = []
    i = 0
    while i < len(items):
        try:
            out.extend(fn(items[i:i + bs]))
            i += bs
        except torch.OutOfMemoryError:
            if DEV == "cuda":
                torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
    return out


def load_seqcls(repo: str, mode: str | None = None, **kw):
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # custom heads are attached after loading; the load report is noise

    mode = mode or os.environ.get("TELISIK_LOAD", "auto")
    if mode == "4bit" and DEV == "cuda":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForSequenceClassification.from_pretrained(
            repo, dtype=torch.bfloat16, quantization_config=q, device_map={"": 0}, **kw).eval()
    m = AutoModelForSequenceClassification.from_pretrained(repo, dtype=torch.bfloat16, device_map="cpu", **kw)
    return m, mode


# --------------------------------------------------------------------------- backends
class Backend:
    name = "base"
    description = ""

    def score_batch(self, texts: list[str]) -> list[tuple[float, str]]:
        raise NotImplementedError


class _NormedLinear(nn.Module):
    def __init__(self, hidden: int, n: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden, dtype=torch.bfloat16)
        self.linear = nn.Linear(hidden, n, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.linear(self.norm(x.to(torch.bfloat16)))


class BucketBackend(Backend):
    """EditLens-style 4-bucket classifier (0 human ... 3 fully AI); score = E[bucket] / 3."""

    def __init__(self, name: str, repo: str, description: str, head: str = "linear",
                 lowercase: bool = False, label_rule: str = "argmax"):
        from transformers import AutoTokenizer

        self.name, self.repo, self.description = name, repo, description
        self.lowercase, self.label_rule = lowercase, label_rule
        self.tok = AutoTokenizer.from_pretrained(repo)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        loaded = load_seqcls(repo)
        if isinstance(loaded, tuple):
            m, mode = loaded
            if head == "normedlinear":
                self._attach_head(m)
            m = place(m, mode)
        else:  # 4-bit, already on the GPU
            m = loaded
            if head == "normedlinear":
                self._attach_head(m)
                m.score.to("cuda")
        m.config.pad_token_id = self.tok.pad_token_id
        self.m = m

    def _attach_head(self, m):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        h = _NormedLinear(m.config.hidden_size, m.config.num_labels)
        with safe_open(hf_hub_download(self.repo, "model.safetensors"), framework="pt") as f:
            h.norm.weight.data.copy_(f.get_tensor("score.norm.weight"))
            h.norm.bias.data.copy_(f.get_tensor("score.norm.bias"))
            h.linear.weight.data.copy_(f.get_tensor("score.linear.weight"))
        m.score = h

    def score_batch(self, texts):
        return batched(self._score_chunk, texts, BATCH)

    @torch.no_grad()
    def _score_chunk(self, chunk):
        out = []
        dev = "cuda" if DEV == "cuda" else "cpu"
        chunk = [t.lower() if self.lowercase else t for t in chunk]
        e = self.tok(chunk, truncation=True, max_length=1024, padding=True, return_tensors="pt").to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            p = self.m(**e).logits.float().softmax(-1)
        k = p.shape[-1]
        scores = (p @ torch.arange(k, device=p.device, dtype=p.dtype)) / (k - 1)
        for s, b in zip(scores.tolist(), p.argmax(-1).tolist()):
            if self.label_rule == "argmax":
                lab = "ai" if b == k - 1 else ("ai_assisted" if b > 0 else "human")
            else:  # thresholds halfway between buckets on the normalized score
                lab = "ai" if s >= 1 - 1 / (2 * (k - 1)) else ("ai_assisted" if s >= 1 / (2 * (k - 1)) else "human")
            out.append((round(s, 4), lab))
        return out


class EditLensOfficialBackend(Backend):
    """Pangram's released EditLens checkpoint (QLoRA adapter on Llama-3.2-3B). Gated on Hugging Face."""

    name = "editlens"
    ADAPTER = os.environ.get("TELISIK_EDITLENS_ADAPTER", "pangram/editlens_Llama-3.2-3B")
    BASE = os.environ.get("TELISIK_EDITLENS_BASE", "unsloth/Llama-3.2-3B")
    description = f"{ADAPTER} (official EditLens checkpoint, Pangram Labs)"
    T_HUMAN = float(os.environ.get("TELISIK_EDITLENS_T_HUMAN", 0.039))
    T_AI = float(os.environ.get("TELISIK_EDITLENS_T_AI", 0.960))

    def __init__(self):
        from huggingface_hub import hf_hub_download
        from peft import PeftModel
        from safetensors import safe_open
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        w = hf_hub_download(self.ADAPTER, "adapter_model.safetensors")
        n_out = 1
        with safe_open(w, "pt") as f:
            for k in f.keys():
                if k.endswith("score.weight") or k.endswith("score.modules_to_save.default.weight"):
                    n_out = f.get_slice(k).get_shape()[0]
        self.n_out = n_out
        self.tok = AutoTokenizer.from_pretrained(self.ADAPTER)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        base = AutoModelForSequenceClassification.from_pretrained(self.BASE, num_labels=n_out,
                                                                  dtype=torch.bfloat16, device_map="cpu")
        base.config.pad_token_id = self.tok.pad_token_id
        merged = PeftModel.from_pretrained(base, self.ADAPTER).merge_and_unload()
        self.m = place(merged)

    def score_batch(self, texts):
        return batched(self._score_chunk, texts, BATCH)

    @torch.no_grad()
    def _score_chunk(self, chunk):
        out = []
        e = self.tok(chunk, truncation=True, max_length=1024, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            lg = self.m(**e).logits.float()
        if self.n_out == 1:
            scores = lg[:, 0].clamp(0, 1)
        else:
            p = lg.softmax(-1)
            scores = p @ ((torch.arange(self.n_out, device=p.device) + 0.5) / self.n_out)
        for s in scores.tolist():
            lab = "ai" if s >= self.T_AI else ("ai_assisted" if s >= self.T_HUMAN else "human")
            out.append((round(s, 4), lab))
        return out


class BinocularsBackend(Backend):
    """Zero-shot detector from Hans et al., ICML 2024 (arXiv:2401.12070).

    Two related causal LMs read the same text. The score is the log-perplexity of the text under
    the performer divided by the cross-perplexity between observer and performer (how surprised
    the performer is, on average, by the observer's next-token distribution). Machine text has a
    low ratio. No training data is involved, so it does not depend on which generators a
    classifier has seen. Both models are streamed from CPU RAM with estafet when needed.

    Labels: raw score below 0.8536 (published low-false-positive threshold) -> ai; between that
    and 0.9015 (published best-accuracy threshold) -> ai_assisted, read as a borderline zone;
    above -> human. The displayed score is 1 / (1 + exp((raw - 0.9015) / 0.03)), so 0.5 sits on
    the accuracy threshold; the raw ratio is kept in the segment as ``raw``.
    """

    name = "binoculars"
    OBSERVER = os.environ.get("TELISIK_BINO_OBSERVER", "tiiuae/falcon-7b")
    PERFORMER = os.environ.get("TELISIK_BINO_PERFORMER", "tiiuae/falcon-7b-instruct")
    T_LOW_FPR = float(os.environ.get("TELISIK_BINO_T_LOW_FPR", 0.8536))
    T_ACC = float(os.environ.get("TELISIK_BINO_T_ACC", 0.9015))
    MAX_TOKENS = 512
    description = f"Binoculars zero-shot ({OBSERVER} / {PERFORMER})"

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.tok = AutoTokenizer.from_pretrained(self.OBSERVER)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.models = []
        for repo in (self.OBSERVER, self.PERFORMER):
            m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map="cpu")
            self.models.append(place(m, "stream", resident=0))
            if DEV == "cuda":
                torch.cuda.empty_cache()

    def raw_scores(self, texts: list[str]) -> list[float]:
        return batched(self._raw_chunk, texts, max(1, BATCH // 4))

    @torch.no_grad()
    def _raw_chunk(self, chunk: list[str]) -> list[float]:
        out: list[float] = []
        e = self.tok(chunk, truncation=True, max_length=self.MAX_TOKENS, padding=True,
                     return_tensors="pt").to(DEV)
        ids, mask = e["input_ids"], e["attention_mask"]
        # one forward per model for the whole batch (weights cross PCIe once); logits stay bf16
        obs = self.models[0](input_ids=ids, attention_mask=mask).logits[:, :-1]
        perf = self.models[1](input_ids=ids, attention_mask=mask).logits[:, :-1]
        for r in range(ids.shape[0]):  # float32 math row by row keeps VRAM small
            m = mask[r, 1:].bool()
            tgt = ids[r, 1:][m]
            perf_logp = perf[r][m].float().log_softmax(-1)
            # log-perplexity of the text under the performer
            log_ppl = -perf_logp.gather(-1, tgt.unsqueeze(-1)).mean()
            # cross-perplexity: observer distribution scored by the performer
            log_xppl = -(obs[r][m].float().softmax(-1) * perf_logp).sum(-1).mean()
            out.append((log_ppl / log_xppl).item())
            del perf_logp
        del obs, perf
        return out

    def score_batch(self, texts):
        import math

        res = []
        for b in self.raw_scores(texts):
            s = 1 / (1 + math.exp((b - self.T_ACC) / 0.03))
            lab = "ai" if b < self.T_LOW_FPR else ("ai_assisted" if b < self.T_ACC else "human")
            res.append((round(s, 4), lab, round(b, 4)))
        return res


class DesklibBackend(Backend):
    name = "desklib"
    REPO = "desklib/ai-text-detector-v1.01"
    description = f"{REPO} (binary DeBERTa-v3 classifier; weak on polished AI text)"

    def __init__(self):
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class _M(PreTrainedModel):
            config_class = AutoConfig

            def __init__(s, c):
                super().__init__(c)
                s.model = AutoModel.from_config(c)
                s.classifier = nn.Linear(c.hidden_size, 1)
                s.post_init()

            def forward(s, input_ids, attention_mask):
                h = s.model(input_ids, attention_mask=attention_mask)[0]
                mk = attention_mask.unsqueeze(-1).float()
                return s.classifier((h * mk).sum(1) / mk.sum(1).clamp(min=1e-9))

        self.tok = AutoTokenizer.from_pretrained(self.REPO)
        self.m = _M.from_pretrained(self.REPO).to(DEV).eval()

    def score_batch(self, texts):
        return batched(self._score_chunk, texts, BATCH)

    @torch.no_grad()
    def _score_chunk(self, chunk):
        e = self.tok(chunk, truncation=True, max_length=768, padding=True, return_tensors="pt").to(DEV)
        return [(round(s, 4), "ai" if s >= 0.9 else ("ai_assisted" if s >= 0.5 else "human"))
                for s in torch.sigmoid(self.m(e["input_ids"], e["attention_mask"]))[:, 0].tolist()]


class DummyBackend(Backend):
    """Deterministic backend for tests and UI work without a GPU (enable with TELISIK_DUMMY=1)."""

    name = "dummy"
    description = "test backend (score from word length)"

    def score_batch(self, texts):
        out = []
        for t in texts:
            words = t.split()
            s = round(min(1.0, sum(len(w) for w in words) / max(1, len(words)) / 10), 4)
            out.append((s, "ai" if s >= 0.8 else ("ai_assisted" if s >= 0.5 else "human")))
        return out


# --------------------------------------------------------------------------- registry
REGISTRY = {
    "editlens": dict(cls=EditLensOfficialBackend, check=("pangram/editlens_Llama-3.2-3B", "adapter_config.json"),
                     gated=True),
    "editlens-v3": dict(
        cls=lambda: BucketBackend("editlens-v3", "DarrenJiaImbue/editlens-qwen3-4b-merged-v3",
                                  "DarrenJiaImbue/editlens-qwen3-4b-merged-v3 (EditLens recipe, 75k examples,"
                                  " 2026 generators)", head="normedlinear"),
        check=("DarrenJiaImbue/editlens-qwen3-4b-merged-v3", "model.safetensors")),
    "editlens-repro-4b": dict(
        cls=lambda: BucketBackend("editlens-repro-4b", "reneeice/editlens-qwen3-4b-repro",
                                  "reneeice/editlens-qwen3-4b-repro (EditLens reproduction, 2.4k examples)",
                                  lowercase=True, label_rule="threshold"),
        check=("reneeice/editlens-qwen3-4b-repro", "model.safetensors.index.json")),
    "binoculars": dict(cls=BinocularsBackend,
                       check=(BinocularsBackend.PERFORMER, "model.safetensors.index.json"),
                       also=(BinocularsBackend.OBSERVER, "model.safetensors.index.json")),
    "desklib": dict(cls=DesklibBackend, check=(DesklibBackend.REPO, "config.json")),
}
ORDER = ["editlens", "editlens-v3", "editlens-repro-4b", "binoculars", "desklib"]

# repos to fetch for each detector (weights + any base model), for `telisik pull`
DOWNLOAD = {
    "editlens": ["pangram/editlens_Llama-3.2-3B", "unsloth/Llama-3.2-3B"],
    "editlens-v3": ["DarrenJiaImbue/editlens-qwen3-4b-merged-v3"],
    "editlens-repro-4b": ["reneeice/editlens-qwen3-4b-repro"],
    "binoculars": ["tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct"],
    "desklib": ["desklib/ai-text-detector-v1.01"],
}
_loaded: dict[str, Backend] = {}
_gated_ok: dict[str, bool] = {}


def _cached(repo: str, filename: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo, filename), str)


def available_backends() -> dict[str, str]:
    """Backends whose weights are present (or reachable, for gated ones), best first."""
    out: dict[str, str] = {}
    for name in ORDER:
        spec = REGISTRY[name]
        repo, fn = spec["check"]
        ok = _cached(repo, fn) and (not spec.get("also") or _cached(*spec["also"]))
        if not ok and spec.get("gated"):
            if name not in _gated_ok:
                try:
                    from huggingface_hub import hf_hub_download
                    hf_hub_download(repo, fn)
                    _gated_ok[name] = True
                except Exception:
                    _gated_ok[name] = False
            ok = _gated_ok[name]
        if ok:
            out[name] = repo
    if os.environ.get("TELISIK_DUMMY") == "1":
        out["dummy"] = DummyBackend.description
    return out


def registry_status() -> list[dict]:
    """Every known detector with whether its weights are present, in preference order."""
    avail = available_backends()
    rows = []
    for name in ORDER:
        spec = REGISTRY[name]
        rows.append(dict(name=name, repos=DOWNLOAD.get(name, [spec["check"][0]]),
                         gated=bool(spec.get("gated")), available=name in avail))
    return rows


def pull(name: str) -> list[str]:
    """Download the weights for one detector (and its base model, if any). Returns the repos fetched."""
    from huggingface_hub import snapshot_download

    if name not in DOWNLOAD:
        raise ValueError(f"model tidak dikenal: {name}; pilih salah satu dari {', '.join(DOWNLOAD)}")
    done = []
    for repo in DOWNLOAD[name]:
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt",
                                                "merges*", "vocab*", "tokenizer*"])
        done.append(repo)
    return done


def unload() -> bool:
    """Drop the loaded model and free its GPU and pinned memory. Returns True if one was loaded."""
    if not _loaded:
        return False
    _loaded.clear()
    import gc
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return True


def get_backend(name: str) -> Backend:
    if name not in _loaded:
        _loaded.clear()  # one model at a time on a consumer GPU
        if DEV == "cuda":
            torch.cuda.empty_cache()
        _loaded[name] = DummyBackend() if name == "dummy" else REGISTRY[name]["cls"]()
    return _loaded[name]


def analyze(text: str, backend: str, window: str = "default") -> dict:
    be = get_backend(backend)
    wins = make_windows(text, WINDOW_SIZES.get(window, 300))
    scored = be.score_batch(wins)
    segs = [Segment(text=w, words=len(w.split()), score=t[0], label=t[1], raw=t[2] if len(t) > 2 else None)
            for w, t in zip(wins, scored)]
    total = sum(x.words for x in segs) or 1
    share = {k: round(100 * sum(x.words for x in segs if x.label == k) / total, 1)
             for k in ("ai", "ai_assisted", "human")}
    mean = sum(x.score * x.words for x in segs) / total
    if share["ai"] >= 50:
        verdict = "Sebagian besar teks terdeteksi dihasilkan AI"
    elif share["ai"] + share["ai_assisted"] >= 50:
        verdict = "Sebagian besar teks terdeteksi dibantu atau disunting AI"
    elif share["human"] >= 90:
        verdict = "Teks terdeteksi sebagai tulisan manusia"
    else:
        verdict = "Campuran tulisan manusia dan AI"
    return {"backend": be.name, "backend_description": be.description, "window": window, "words": total,
            "segments": [asdict(x) for x in segs], "share": share, "mean_score": round(mean, 4),
            "verdict": verdict}
