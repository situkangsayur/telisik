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


# --------------------------------------------------------------------------- loading
def _model_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def place(model: nn.Module, mode: str | None = None) -> nn.Module:
    """Put a CPU-loaded bf16 model on the GPU, streaming it with estafet when it does not fit."""
    mode = mode or os.environ.get("TELISIK_LOAD", "auto")
    if DEV != "cuda":
        return model.eval()
    free = torch.cuda.mem_get_info()[0]
    if mode == "auto" and _model_bytes(model) < free - 2 * 2**30:
        return model.to("cuda").eval()
    from estafet import stream_model

    return stream_model(model, "cuda", resident_layers="auto").eval()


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

    @torch.no_grad()
    def score_batch(self, texts):
        out = []
        dev = "cuda" if DEV == "cuda" else "cpu"
        for i in range(0, len(texts), BATCH):
            chunk = [t.lower() if self.lowercase else t for t in texts[i:i + BATCH]]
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

    @torch.no_grad()
    def score_batch(self, texts):
        out = []
        for i in range(0, len(texts), BATCH):
            e = self.tok(texts[i:i + BATCH], truncation=True, max_length=1024, padding=True,
                         return_tensors="pt").to(DEV)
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

    @torch.no_grad()
    def score_batch(self, texts):
        out = []
        for i in range(0, len(texts), BATCH):
            e = self.tok(texts[i:i + BATCH], truncation=True, max_length=768, padding=True,
                         return_tensors="pt").to(DEV)
            for s in torch.sigmoid(self.m(e["input_ids"], e["attention_mask"]))[:, 0].tolist():
                out.append((round(s, 4), "ai" if s >= 0.9 else ("ai_assisted" if s >= 0.5 else "human")))
        return out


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
    "desklib": dict(cls=DesklibBackend, check=(DesklibBackend.REPO, "config.json")),
}
ORDER = ["editlens", "editlens-v3", "editlens-repro-4b", "desklib"]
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
        ok = _cached(repo, fn)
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
    segs = [Segment(text=w, words=len(w.split()), score=s, label=lab) for w, (s, lab) in zip(wins, scored)]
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
