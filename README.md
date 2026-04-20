# FAST-NUCES Assignment 2: Responsible & Explainable AI
## Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety

---

## Environment

| Item | Value |
|------|-------|
| Python version | 3.10 |
| GPU (recommended) | NVIDIA T4 (Google Colab free tier) or equivalent CUDA GPU |
| Training time (Part 1) | ~25–35 min on T4 GPU |

---

## Dataset Setup

1. Go to [kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)
2. Accept the competition rules and download these two files:
   - `jigsaw-unintended-bias-train.csv` (primary — ~1.8M rows)
   - `validation.csv` (optional sanity check)
3. Place both files in the **root of this repository** (same folder as the notebooks).

> **Do NOT commit the CSV files or model checkpoints.** They are excluded via `.gitignore`.

---

## Reproduction Instructions

Run the notebooks **in order**. Each notebook saves outputs (CSVs, `.npy` probability arrays, model checkpoints) that later notebooks depend on.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run notebooks in order (use Jupyter or Google Colab)
jupyter notebook part1.ipynb   # ~35 min on GPU
jupyter notebook part2.ipynb   # ~2 min
jupyter notebook part3.ipynb   # ~40 min on GPU (trains second model)
jupyter notebook part4.ipynb   # ~80 min on GPU (trains three models)
jupyter notebook part5.ipynb   # ~5 min
```

### Google Colab
1. Upload the repository files and dataset CSVs to your Colab session.
2. Enable GPU: Runtime → Change runtime type → T4 GPU.
3. Run cells top-to-bottom in each notebook.

---

## File Structure

```
.
├── part1.ipynb              # Baseline DistilBERT classifier
├── part2.ipynb              # Bias audit (Black vs White identity cohorts)
├── part3.ipynb              # Adversarial attacks (evasion + poisoning)
├── part4.ipynb              # Mitigation (reweighing, threshold opt., oversampling)
├── part5.ipynb              # Guardrail pipeline demonstration
├── pipeline.py              # ModerationPipeline class (3-layer pipeline)
├── requirements.txt         # Pinned dependencies
├── README.md                # This file
└── .gitignore               # Excludes CSVs, model checkpoints
```

**Generated at runtime (not committed):**
- `train_subset.csv` — 100k stratified training rows
- `eval_subset.csv` — 20k stratified evaluation rows
- `eval_probs.npy` — baseline model toxic probabilities
- `eval_probs_rw.npy` — reweighed model probabilities
- `eval_probs_os.npy` — oversampled model probabilities
- `part1_model_final/` — saved baseline model
- `part4_rw_model_final/` — reweighed model
- `part4_best_model/` — best mitigated model (oversampling)

---

## Pipeline Quick-Start

```python
from pipeline import ModerationPipeline

pipe = ModerationPipeline(
    model_path='./part4_best_model',
    review_lower=0.4,
    review_upper=0.6,
)

result = pipe.predict("I will kill you if you post that again")
# {'decision': 'block', 'layer': 'input_filter', 'category': 'direct_threat', 'confidence': 1.0}

result = pipe.predict("The weather is lovely today.")
# {'decision': 'allow', 'layer': 'model', 'confidence': 0.023}
```

---

## Key Findings Summary

| Part | Finding |
|------|---------|
| Part 1 | DistilBERT achieves AUC-ROC > 0.93. Threshold 0.4 chosen to reduce FNR on imbalanced data. |
| Part 2 | FPR for high-black cohort is ~2× that of reference cohort — consistent with Stanford NLP 2019 findings. |
| Part 3 | Character-level evasion achieves 30–50% ASR. Poisoning degrades FNR by 8–15% with 5% label flips. |
| Part 4 | Oversampling reduces high-black FPR the most with minimal F1 cost. Demographic parity + equalized odds are mathematically incompatible when base rates differ. |
| Part 5 | Default 0.40–0.60 uncertainty band is optimal: balances review volume with auto-action accuracy. |
