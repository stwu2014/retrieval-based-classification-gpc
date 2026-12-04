# Deprecated notebooks

The self-contained notebooks used for the v1 runs, kept for reference and reproducibility. They
duplicate the training and evaluation logic that now lives in the package and get no further fixes.

| here | replaced by |
|---|---|
| `finetune_lora.ipynb`, `finetune_full.ipynb` (`build_finetune_notebooks.py`) | `../train_embedder_thin.ipynb` |
| `finetune_reranker*.ipynb` (Colab, Databricks, RunPod; `build_reranker_notebook.py`) | `../train_reranker_thin.ipynb` |
| `eval_reranker*.ipynb` (bundle-based; `build_eval_reranker_notebook.py`) | `../eval_thin.ipynb` |
| `eda_marimo.py` (marimo; `__marimo__/` is its session cache) | `../eda.ipynb` |

Runs started in these notebooks can't be resumed by the new code (different checkpoint and config
layout): finish them here. The builders still work from this folder
(`python notebooks/trash/build_reranker_notebook.py ...` writes next to itself).
