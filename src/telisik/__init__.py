"""Telisik: check how much of a text was generated or edited by AI, on your own GPU."""
import os as _os

# less fragmentation when estafet slots and activations share a small GPU
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.1"
