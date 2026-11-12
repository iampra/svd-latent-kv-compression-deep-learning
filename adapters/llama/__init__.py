"""Inference-only latent KV compression for Hugging Face Llama models."""

from .adapter import install, uninstall
from .cache import LlamaLatentCache

__all__ = ["install", "uninstall", "LlamaLatentCache"]
