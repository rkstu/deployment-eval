"""Upload a release folder to a private Hugging Face dataset repo.

Usage (repo root):
    HF_UPLOAD_KEY=... compl-ai/.venv/bin/python internal_context/spar_midterm/scripts/push_hf.py <release_dir> <owner/repo> [--public-subset] [--make-public]

Creates the repo private and uploads; --make-public switches it to public only after the upload
succeeded and the remote file list matches. The token comes from HF_UPLOAD_KEY. validation/key.csv is never uploaded, so the sheets
stay blind until labelling ends. --public-subset uploads only what the public release may hold
(no conditions/ text and no raw logs, because they contain unlicensed AISPA prompts).
"""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

PUBLIC_EXCLUDE = ["conditions/*", "logs/*", "validation/key.csv"]
PRIVATE_EXCLUDE = ["validation/key.csv"]


def main():
    rel, repo = Path(sys.argv[1]), sys.argv[2]
    public_subset = "--public-subset" in sys.argv
    token = os.environ.get("HF_UPLOAD_KEY")
    if not token:
        sys.exit("Set HF_UPLOAD_KEY")
    api = HfApi(token=token)
    print("uploading as", api.whoami()["name"])
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(Path(__file__).with_name("hf_dataset_card.md")),
                    path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    api.upload_folder(folder_path=str(rel), repo_id=repo, repo_type="dataset",
                      ignore_patterns=PUBLIC_EXCLUDE if public_subset else PRIVATE_EXCLUDE,
                      commit_message=f"Upload {rel.name}")
    remote = set(api.list_repo_files(repo, repo_type="dataset"))
    local = {str(p.relative_to(rel)) for p in rel.rglob("*") if p.is_file()} - {"validation/key.csv"}
    missing = local - remote
    if missing:
        sys.exit(f"upload incomplete, still private; missing {len(missing)} files, e.g. {sorted(missing)[:3]}")
    if "--make-public" in sys.argv:
        api.update_repo_settings(repo, repo_type="dataset", private=False)
    info = api.repo_info(repo, repo_type="dataset")
    print(f"done: https://huggingface.co/datasets/{repo} (private={info.private}, {len(remote)} files)")


if __name__ == "__main__":
    main()
