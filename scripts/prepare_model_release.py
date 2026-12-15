"""Record the SHA-256 of the production model files in model_manifest.json.

Run this after training/calibrating, then publish the same files as release assets:

    python scripts/prepare_model_release.py
    gh release create models-v1 models/production/stegonet_best.pt \
        models/production/calibrator.json models/production/validation_scores.csv

Commit model_manifest.json afterwards. The app downloads the files from the release
and refuses any whose SHA-256 differs from the committed manifest.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FILES = ["stegonet_best.pt", "calibrator.json", "validation_scores.csv"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=ROOT_DIR / "models" / "production")
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "model_manifest.json")
    parser.add_argument("--tag", default="models-v1", help="Release tag the files are published under.")
    parser.add_argument("--repo", default="ankitajain-cyber/Stegoproof", help="GitHub owner/repo.")
    args = parser.parse_args()

    files = {}
    for name in DEFAULT_FILES:
        path = args.model_dir / name
        if not path.is_file():
            print(f"skip   {name} (not found in {args.model_dir})")
            continue
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"hashed {name}  {files[name]}")

    if not files:
        raise SystemExit("No model files found; nothing written.")

    manifest = {
        "release_url": f"https://github.com/{args.repo}/releases/download/{args.tag}",
        "files": files,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.manifest}")
    assets = " ".join(str(args.model_dir / n) for n in files)
    print(f"Now publish the files:\n  gh release create {args.tag} {assets} --repo {args.repo}")


if __name__ == "__main__":
    main()
