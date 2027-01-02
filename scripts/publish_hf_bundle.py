"""Stage and optionally publish the burmese-tokopt HuggingFace Hub release bundle.

By default runs in safe **dry-run / staging mode** (creates ``release_hf/`` with clean cards
and copies the verified JSONL datasets + zero-resize Gemma-4 tokenizer without uploading).
Pass ``--push --namespace <your-hf-username>`` once logged in via ``huggingface-cli login``
to publish live to HuggingFace Hub!

Usage:
  uv run python scripts/publish_hf_bundle.py
  uv run --extra hf python scripts/publish_hf_bundle.py --push --namespace max2o69
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def stage_bundle() -> tuple[Path, Path]:
    ds_dir = REPO_ROOT / "release_hf" / "blimp_myanmar"
    ds_dir.mkdir(parents=True, exist_ok=True)

    copies = [
        (REPO_ROOT / "data" / "blimp_myanmar_draft.jsonl", ds_dir / "blimp_myanmar_240.jsonl"),
        (REPO_ROOT / "data" / "blimp_myanmar_spoken_60.jsonl", ds_dir / "blimp_myanmar_spoken_60.jsonl"),
        (REPO_ROOT / "data" / "blimp_myanmar_spoken_120.jsonl", ds_dir / "blimp_myanmar_spoken_120.jsonl"),
        (REPO_ROOT / "data" / "myanmar_soul_dpo_120.jsonl", ds_dir / "myanmar_soul_dpo_120.jsonl"),
        (REPO_ROOT / "data" / "myanmar_soul_dpo_200.jsonl", ds_dir / "myanmar_soul_dpo_200.jsonl"),
        (REPO_ROOT / "data" / "myanmar_soul_dpo_260.jsonl", ds_dir / "myanmar_soul_dpo_260.jsonl"),
        (REPO_ROOT / "data" / "spoken_burmese_chat_60.jsonl", ds_dir / "spoken_burmese_chat_60.jsonl"),
    ]
    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Missing dataset source: {src}")
        shutil.copy2(src, dst)

    tok_dir = REPO_ROOT / "dist" / "gemma4_e4b_myanmar"
    if not (tok_dir / "tokenizer.json").exists():
        raise FileNotFoundError(f"Missing zero-resize Gemma-4 tokenizer: {tok_dir / 'tokenizer.json'}")
    return ds_dir, tok_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage or publish burmese-tokopt HuggingFace Hub bundle.")
    parser.add_argument("--push", action="store_true", help="Upload staged repos to HuggingFace Hub.")
    parser.add_argument("--namespace", default="max2o69", help="HuggingFace username or org.")
    args = parser.parse_args()

    ds_dir, tok_dir = stage_bundle()
    ds_repo = f"{args.namespace}/blimp-myanmar"
    tok_repo = f"{args.namespace}/gemma-4-myanmar-zero-resize-tokenizer"

    print(f"[STAGED] Dataset folder  : {ds_dir} -> hf://datasets/{ds_repo}")
    print(f"[STAGED] Tokenizer folder: {tok_dir} -> hf://{tok_repo}")
    for p in sorted(ds_dir.iterdir()):
        print(f"  - dataset/{p.name} ({p.stat().st_size:,} B)")
    for p in sorted(tok_dir.iterdir()):
        print(f"  - tokenizer/{p.name} ({p.stat().st_size:,} B)")

    if not args.push:
        print("\nDry-run complete (no network upload). Run with --push --namespace <user> to publish.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=ds_repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(ds_dir), repo_id=ds_repo, repo_type="dataset")
    print(f"[PUBLISHED] https://huggingface.co/datasets/{ds_repo}")

    api.create_repo(repo_id=tok_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(tok_dir), repo_id=tok_repo, repo_type="model")
    print(f"[PUBLISHED] https://huggingface.co/{tok_repo}")


if __name__ == "__main__":
    main()
