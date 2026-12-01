"""Resolve a trusted, revision-pinned model bundle and verify before loading."""
import os
import re
from pathlib import Path

from huggingface_hub import snapshot_download

from api.config import ROOT, Settings
from api.model_manager import MODEL_IDS, REQUIRED, ModelManager


def resolve_models() -> Path:
    repo = os.environ.get("SENTIMENT_MODEL_REPO")
    revision = os.environ.get("SENTIMENT_MODEL_REVISION")
    if repo or revision:
        if not repo or not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("A model repository and its full immutable commit SHA are required")
        files = [name for model in MODEL_IDS for name in REQUIRED[model]]
        model_dir = Path(snapshot_download(repo_id=repo, repo_type="model", revision=revision,
                                           allow_patterns=files))
    else:
        model_dir = Path(os.environ.get("SENTIMENT_MODEL_DIR", ROOT / "models"))
    manager = ModelManager(Settings(model_dir=model_dir, report_dir=ROOT / "reports", device="cpu"))
    for model in MODEL_IDS:
        manager._verify(model)
    return model_dir.resolve()
