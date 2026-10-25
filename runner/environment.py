"""Load only the Hugging Face credential from the repository's local .env."""

import os
from pathlib import Path


def load_hf_token(path=None):
    """Existing HF_TOKEN wins; support the user's lowercase hf_token spelling.

    Do not log values, expand variable substitutions, or export unrelated keys.
    """
    if os.environ.get("HF_TOKEN"):
        return True
    path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return False
    from dotenv import dotenv_values

    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
    token = next((values.get(name) for name in ("HF_TOKEN", "hf_token", "HUGGING_FACE_HUB_TOKEN")
                  if values.get(name)), None)
    if token:
        os.environ["HF_TOKEN"] = token
        return True
    return False
