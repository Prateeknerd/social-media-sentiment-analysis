"""Create separate, reviewable Space and frozen-model bundles without uploading."""
import argparse
import shutil
from pathlib import Path

from api.config import ROOT, Settings
from api.model_manager import MODEL_IDS, REQUIRED, ModelManager

REPORTS = ("final_evaluation_manifest.json", "final_test_results.json", "model_inference_benchmark.json",
           "traditional_validation_results.json", "transformer_validation_results.json")


def prepare_space(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name in ("api", "src", "dashboard", "deployment"):
        for source in (ROOT / name).rglob("*.py"):
            if source.is_symlink():
                raise ValueError("Space bundle does not accept symbolic links")
            dest = output / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    (output / "deployment").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "deployment" / "requirements.txt", output / "deployment" / "requirements.txt")
    (output / ".streamlit").mkdir()
    shutil.copy2(ROOT / ".streamlit" / "config.toml", output / ".streamlit" / "config.toml")
    (output / "docker").mkdir()
    for name in ("requirements-api.txt", "requirements-dashboard.txt"):
        shutil.copy2(ROOT / "docker" / name, output / "docker" / name)
    (output / "reports").mkdir()
    for name in REPORTS:
        shutil.copy2(ROOT / "reports" / name, output / "reports" / name)
    shutil.copy2(ROOT / "deployment" / "Dockerfile", output / "Dockerfile")
    shutil.copy2(ROOT / "deployment" / "space_README.md", output / "README.md")


def prepare_models(output: Path) -> None:
    model_dir = ROOT / "models"
    manager = ModelManager(Settings(model_dir=model_dir, report_dir=ROOT / "reports", device="cpu"))
    for model in MODEL_IDS:
        manager._verify(model)
    output.mkdir(parents=True, exist_ok=False)
    for files in REQUIRED.values():
        for name in files:
            dest = output / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(model_dir / name, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("space", "models"))
    parser.add_argument("output", type=Path, help="A new directory outside the Git repository")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("Output must be outside the repository")
    (prepare_space if args.kind == "space" else prepare_models)(output)
    print(f"Prepared {args.kind} bundle at {output}")


if __name__ == "__main__":
    main()
