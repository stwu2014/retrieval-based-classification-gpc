# Reranker evaluation on Shopify test (2026-11-28)

The fine-tuned Qwen3-Reranker-0.6B models reranking the best embedder's top-20 shortlists, on the full
Shopify test split (9,587 products, English titles). Run on Colab with the retired
`notebooks/trash/eval_reranker.ipynb`.

**Provenance.** The run folders (`metrics.json`, `predictions.jsonl`) were written to Google Drive
(`MyDrive/retrieval-based-classification/artifacts/eval/`) and never copied into this repo. The numbers
below were transcribed from the notebook's printed output, as pasted into a working session on
2026-11-28; `reranker_alpha_sweep_2026-11-28.csv` holds every row of both alpha sweeps. To reproduce or
re-score them, copy the Drive folders into `artifacts/eval/`, or re-run `eval_thin.ipynb` section 5.

| | |
|---|---|
| Shortlists | `qwen3-embedding-0.6B-1024D-full-llm-en-masking-v1-en` (top 20, translated titles) |
| LoRA reranker | `swu612/rbc-qwen3-reranker-lora-en-v1` → run `…-en-rerank-rbc-qwen3-reranker-lora-en-v1_fc64ec2c` |
| Full reranker | `swu612/rbc-qwen3-reranker-full-en-v1` → run `…-en-rerank-rbc-qwen3-reranker-full-en-v1_e2aa8a4f` |
| Blend | final = alpha × P(yes) + (1 − alpha) × cosine; alpha 0 = embedding order, 1 = reranker only |
| Blend `norm` | `none`: raw scores; `minmax`: both rescaled to [0, 1] within each product's shortlist |

## Main results (norm = none)

| Ranking | acc@1 | R@5 | R@10 | R@20 | mrr@10 | L1 acc@1 | hier F1@1 | top-1 too broad | too specific |
|---|---|---|---|---|---|---|---|---|---|
| Embedding only (alpha 0) | 0.429 | 0.650 | 0.718 | 0.772 | 0.523 | 0.740 | 0.619 | 1.4% | 5.9% |
| LoRA reranker only (alpha 1) | 0.425 | 0.640 | 0.713 | 0.772 | 0.517 | 0.721 | 0.612 | 3.1% | 4.3% |
| Full reranker only (alpha 1) | 0.421 | 0.635 | 0.711 | 0.772 | 0.512 | 0.723 | 0.607 | 2.3% | 4.7% |
| LoRA, blended (alpha 0.3) | 0.463 | 0.672 | 0.731 | 0.772 | 0.553 | 0.750 | 0.641 | 1.9% | 5.0% |
| **Full, blended (alpha 0.3)** | **0.465** | **0.673** | **0.732** | 0.772 | **0.555** | **0.756** | **0.643** | 1.5% | 5.0% |

With min-max normalization the best blends are alpha 0.4: LoRA 0.463, full 0.466 acc@1 (same R@20).

## Findings

- **The reranker alone doesn't beat the embedder** (0.425 / 0.421 vs 0.429 acc@1) and picks too-broad
  categories more often (3.1% / 2.3% vs 1.4%).
- **Blended, it adds +3.4 to +3.7 acc@1 and +3 mrr@10**; the best alphas (0.3–0.4) keep most of the
  weight on the cosine.
- **LoRA and full fine-tuning are indistinguishable** (0.463 vs 0.465): capacity is not the limit.
- **R@20 is fixed at 0.772**: reranking only reorders the shortlist; 22.8% of products can't be fixed.
- **Alpha was chosen on the test set**, so the blended numbers are slightly optimistic.

## Related results

- **Training validation, LoRA reranker** (best checkpoint, step 300): acc@1 0.378, mrr 0.516,
  top-1 ancestor 0.072, P(yes) gold 0.180 vs negatives 0.045. On the same validation groups the
  fine-tuned embedder ranks the gold first for 0.845 (base embedder 0.262): the groups were built from
  an embedder that had seen these titles, so they are much easier than test shortlists.
- **Base Qwen3-Reranker-0.6B, not fine-tuned** (2026-11-24, 500-row sample, `full-llm-v1` shortlists on
  original titles, alpha 1): acc@1 0.276 vs 0.358 for the embedding order on the same rows; recall
  ceiling 0.762. Saved in `artifacts/eval/qwen3-embedding-0.6B-1024D-full-llm-v1-rerank-Qwen3-Reranker-0.6B_a0761aae/`.
