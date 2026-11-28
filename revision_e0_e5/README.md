# TRIZ-RAG: post-review analyses E0–E5

This directory is an additive revision to https://github.com/ruchaya/TRIZ-RAG. The manuscript supplementary archive contains data and documentation, not executable code. Obtain `Supplementary_Data_E0_E5.zip` from the journal materials or the authors, and extract it into a local directory, here called `supplementary_data`. Do not commit that archive, private coordinator records, model weights, or assessment identity keys to GitHub.

## Recompute reported analyses

Use Python 3.11 or later in a compatible environment. From the repository root:

```sh
python -m venv .venv
# Activate the virtual environment using the command appropriate to your shell.
python -m pip install -r revision_e0_e5/requirements.txt
python revision_e0_e5/recompute_revision.py --data-root supplementary_data --out reproduced_results
```

The script checks the SHA-256 input manifest and recomputes the final paired agreement, preference and retrieval-rating comparisons (E0, E1, E2, E3, E5), and the E5 archived overlap and source-retention counts. It checks key manuscript-defining results. The analysis uses submitted scores; it is not evidence of unaided independent human assessment. The E3/E5 data preserve the original disclosure metadata and later version history. E4 is a design and bench-test protocol, not a completed performance experiment.

## Retrieval and generation

```sh
python revision_e0_e5/retrieval/e3_retrieval.py --data-root supplementary_data --out reproduced_e3
```

This replays the exploratory E3 lexical/latent retrieval on the frozen 4,833-record corpus, using the archived benchmark and mechanism-query specifications. E5 is a comparison of archived rankings, not a new index build over the 5,531-record source family.

For E1, install `requirements-generation.txt` in a compatible environment. The supplied runners preserve the archived generation/recovery implementation. Make a **new working copy** of `supplementary_data/E1/generation/E1E2_setup` under a separate E1 working directory, provide the recorded GGUF model (see the runner and generation logs for model and model hash), and set `TRIZ_E1_WORKDIR` to that directory. The initial runner creates `E1E2_run_v2`; the recovery runner requires the original seven affected calls and their recorded layout. Do not run either against the immutable archived results or assume a new inference reproduces the exact generated text. The archived generation outputs are the primary evidence. The original and recovery runs were not rerun for this delivery.

`audit_reference/` and `historical/` preserve archived processing implementations and historical analysis source. These scripts retain original folder conventions and require the corresponding archived working layouts; they are reference implementations, not additional portable entry points. The portable numerical replay is `recompute_revision.py`. The full corpus and other source materials require appropriate redistribution rights.
