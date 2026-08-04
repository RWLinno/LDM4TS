# SERVICE_CONFIG_AUDIT.md

Reconstructed 2026-08-04 (git-tracked). Secrets stored only in ../../.secrets.env (chmod 600,
outside repo). No secret values here.

| Service | Status | Detail |
|---------|--------|--------|
| GPU | OK | 2x A800-80GB (GPU 1 free; GPU 0 partially shared, both usable per D0.1). Driver 535 / CUDA 12.2 / nvcc 12.9. |
| Conda env LDM4TS | OK | Python 3.9, torch 2.3.1+cu121, transformers 4.44.2, diffusers 0.32.1. CUDA available, 2 devices. |
| GitHub origin | OK/correct | https://github.com/RWLinno/LDM4TS.git. Branch IF from v2@aec425d. |
| github.com web | UNSTABLE | curl https://github.com HTTP 000 (timeout); but api.github.com/codeload + git ls-remote (retry) OK. Retry git ops. No push without author auth. |
| HF token (original) | EXPIRED | topoprm_0509 -> 401. |
| HF token (replacement) | VALID | user rwlinno, write access (may upload public checkpoints). |
| HF models | OK | bert-base-uncased + CompVis/stable-diffusion-v1-4 downloadable. |
| W&B | VALID | key OK, entity rwlinno. Default WANDB_MODE=offline until author confirms online policy. |
| Google Drive | BLOCKED | HTTP 000. Datasets obtained from HF mirror instead (DATASET_PROVENANCE). |
| Datasets/ckpt/preds | MISSING in handoff | datasets recovered from HF; no checkpoints/raw preds (retrain from scratch). |
| LaTeX | OK | texlive installed; original paper compiles (33 pages, no undefined refs). |

Secret handling: .gitignore hardened (.env/.secrets.env/*.key/tokens/caches). Secret scans clean.
