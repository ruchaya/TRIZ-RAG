# TRIZ-RAG for precision livestock farming

Code companion to **From Technical Trade-offs to Design Concepts in Precision Livestock Farming: Evidence-Grounded TRIZ-RAG with Scientific Literature and Patents**.

This update combines the original prototype source from the 4 October 2026 package (v1.0.0) with the post-review E0–E5 scripts. It retains the original algorithm rather than replacing it with a statistical-analysis-only repository. It is a proposed repository update, not a published release.

## Repository map

- `src/local_triz/`: ingestion, TF-IDF/SVD-384/RRF retrieval, bounded TRIZ scaffold, card and trace generation, CLI.
- `configs/`, `tests/`: original configuration and core test. The prototype uses a lexical/latent SVD channel, not a neural embedding model. The TRIZ scaffold is heuristic, not validated expert TRIZ.
- `data/benchmarks/`: 26 author-curated problem statements.
- `scripts/`: historical S1–S4 generation runner, analysis and figure scripts.
- `revision_e0_e5/`: numerical replay of E0/E1/E2/E3/E5, E1 generation and recovery runners, E3 retrieval, archived reference audit scripts. E4 is an engineering dossier and proposed test protocol; there is no completed physical test to reproduce. E5 compares archived rankings, not a newly reindexed expanded corpus.

## Install and test the historical prototype

From the repository root, using Python 3.11 or later in a compatible environment:

```sh
python -m pip install -r requirements-lock.txt
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
local-triz --help
```

The original CLI uses the repository-relative paths. Obtain the two original raw tables as described in `data/README.md` and then run:

```sh
local-triz build
local-triz solve --problem-id TC-14 --top-k 10
local-triz validate-citations outputs/cards/TC-14.json
```

The historical `validate-citations` command checks that evidence identifiers and quotes are nonempty; it does not verify their semantic support or external validity. Original configuration files are preserved for reference; the actual prototype parameters are defined in source.

## Historical experiments

`scripts/experiments/s3_s4/run_qwen_s3_s4_exact_top10.py --help` lists parameters for an actual local model execution. Supply the exact archived S2 JSON evidence packet, original benchmark JSONL, GGUF weights and compatible llama.cpp executable; these are not bundled here. `scripts/analysis/summarize_results.py` requires the original v1.0.0 data/results/supplementary layout (including the archived workbooks, S1/S2 raw output CSV and relevance summary files); restore these locally from the original archive without committing them. The script computes historical summaries, not the final revised manuscript numbers. `scripts/analysis/make_figures.py` uses those summaries. See `docs/HISTORICAL_INPUTS.md`.

## Revised analyses E0–E5

Obtain `Supplementary_Data_E0_E5.zip` separately from the journal materials or authors; extract it to `supplementary_data/` (the directory containing its manifest and experiment folders).

```sh
python -m pip install -r revision_e0_e5/requirements.txt
python revision_e0_e5/recompute_revision.py --data-root supplementary_data --out reproduced_results
python revision_e0_e5/retrieval/e3_retrieval.py --data-root supplementary_data --out reproduced_e3
```

See `revision_e0_e5/README.md` for E1 generation and recovery, exact inputs, archived-reference scripts, and limitations. Original model outputs are not replaced by new runs; assessment records and their provenance remain separate data. A numerical replay does not independently verify the evaluation procedure.

## Data, license and citation

The journal supplementary archive contains experimental data and documentation; code is maintained here. Raw bibliographic and patent records, source excerpts, evaluator files, coordinator keys, manuscript versions, and model weights are deliberately omitted from this code update. Obtain the required inputs separately and check third-party rights. No repository-wide reuse license has been approved; see `LICENSE.md`. Update the release metadata and citation after author approval and actual publication.

Repository: https://github.com/ruchaya/TRIZ-RAG
