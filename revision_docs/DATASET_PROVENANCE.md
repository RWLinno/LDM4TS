# DATASET_PROVENANCE.md

Reconstructed 2026-08-04 (git-tracked).

Handoff had NO datasets (D0.2). Legacy README points to Google Drive + Baidu Drive. On this
server Google is UNREACHABLE (HTTP 000; gdown fails); Baidu needs interactive login.

Resolution: downloaded equivalent standard datasets from the OFFICIAL HF mirror
`thuml/Time-Series-Library` (thuml = the authoritative Time-Series-Library source that the
Drive folder itself mirrors), via huggingface_hub.snapshot_download.

- Immutable raw copy: datasets_raw/ (253 MB). Symlinked into code_working/dataset/ to match
  script paths (./dataset/ETT-small/ etc).
- Files: ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv, weather/weather.csv, electricity/electricity.csv,
  exchange_rate/exchange_rate.csv, illness/national_illness.csv, traffic/traffic.csv.
- Format verified: standard TSLib CSV (date + vars, OT last).

FOLLOW-UP (D0.2b): author to confirm this HF mirror's preprocessing/splits match the original
Drive snapshot before final tables, OR provide the exact snapshot via a reachable channel.
Phase 3 TODO: record SHA256 of each CSV for reproducibility.
