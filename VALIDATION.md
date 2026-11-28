# Validation of this proposed code bundle

- Original core test: `PYTHONPATH=src python -m pytest -q -p no:cacheprovider` — 1 passed.
- Original CLI and historical S3/S4 runner: help output verified.
- Revised statistical replay: `python revision_e0_e5/recompute_revision.py --data-root <extracted journal data> --out <new results directory>` — PASS (E0/E1/E2 paired results, 12 E3/E5 contrasts, E5 overlap and retention, input manifest).
- No new model inference, new E3 index construction or Expanded-5531 reindexing was executed for this code bundle. The original v1.0.0 source is retained; full end-to-end runs require separately available inputs.
