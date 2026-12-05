# Explainable Sensitivity-Aware Encryption Policy Framework for Adaptive Enterprise Email Security

Official experimental codebase and reproducibility package for the paper:

> **Explainable Sensitivity-Aware Encryption Policy Framework for Adaptive Enterprise Email Security Using Hybrid AES--ECC Cryptography**  
> Hussein Aly Jad, Nada Amr Shaheen, Mohammed Haytham Allam, Abdelrahman Mohamed Youssef, Mona Kashkoush

---

## Repository Structure

```text
.
├── README.md
└── code/
    ├── config.py                  # Global paths, feature definitions, policy thresholds
    ├── setup_data.py              # Dataset download/preparation helper
    ├── data_loader.py             # Enron CSV parser and SpamAssassin loader
    ├── feature_extraction.py      # 15 structural + regex sensitivity features
    ├── sensitivity_scorer.py      # Deterministic rule-based sensitivity scorer
    ├── model_trainer.py           # Random Forest training, 5-fold CV, ablations
    ├── shap_explainer.py          # SHAP TreeExplainer global/local plots & metrics
    ├── encryption_engine.py       # Adaptive hybrid AES-GCM/CBC + ECDH (SECP256R1) + SHA2/SHA3
    ├── latency_benchmark.py       # Pipeline stage latency, decryption, and payload scaling (2 KB–5 MB)
    ├── cross_dataset.py           # Cross-dataset evaluation (SpamAssassin & Synthetic Modern Enterprise)
    ├── generate_figures.py        # Publication figure generation
    ├── generate_architecture.py   # Framework architecture diagram generator
    ├── run_pipeline.py            # End-to-end experiment runner
    ├── requirements.txt           # Python dependencies
    ├── data/                      # Input corpora (Enron CSV, SpamAssassin)
    ├── figures/                   # Generated PNG figures
    ├── model/                     # Saved Random Forest model (sensitivity_model.joblib)
    └── results/                   # Saved summary metrics (results_summary.json)
```

---

## 1. Environment Setup

Python **3.10+** is recommended. Create a virtual environment and install dependencies:

```bash
git clone https://github.com/gbas744/XAI.git
cd XAI/code
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install required packages:

```bash
pip install -r requirements.txt
```

---

## 2. Dataset Preparation

The pipeline evaluates three corpora:

1. **Enron Email Dataset (50,000 emails):**
   - Place `emails.csv` in `code/data/emails.csv` (from the [CMU Enron Email Dataset](https://www.cs.cmu.edu/~enron/) / Kaggle Enron CSV).
2. **SpamAssassin Public Corpus (4,146 emails):**
   - Download `20030228_easy_ham.tar.bz2`, `20030228_hard_ham.tar.bz2`, and `20050311_spam_2.tar.bz2` from [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/) and extract them under `code/data/data/spamassassin/` (`easy_ham/`, `hard_ham/`, `spam_2/`).
   - You can also run the helper script if included for automated setup:
     ```bash
     python setup_data.py
     ```
3. **Synthetic Modern Enterprise Corpus (3,000 emails):**
   - Generated programmatically inside `cross_dataset.py` during execution (no external download required).

---

## 3. Reproducing All Experiments

Run the full end-to-end pipeline from inside `code/`:

```bash
cd code
python run_pipeline.py
```

`run_pipeline.py` executes all experimental stages in sequence:
1. Loads and parses 50,000 Enron emails (`data_loader.py`).
2. Extracts 15 structural and semantic sensitivity features (`feature_extraction.py`).
3. Computes rule-based sensitivity scores and policy classes (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) (`sensitivity_scorer.py`).
4. Trains the Random Forest regression proxy (`80/20` stratified holdout: 40,000 train / 10,000 test), runs 5-fold stratified cross-validation, and evaluates feature ablations (`model_trainer.py`).
5. Computes SHAP `TreeExplainer` attributions, local additivity error, and 5-fold attribution stability metrics (`shap_explainer.py`).
6. Verifies hybrid AES--ECC encryption/decryption round-trips and benchmarks end-to-end latency, decryption time, wire overhead, and payload scaling from `2 KB` to `5 MB` (`encryption_engine.py`, `latency_benchmark.py`).
7. Evaluates cross-dataset generalisation on SpamAssassin and the Synthetic Modern Enterprise Corpus (`cross_dataset.py`).
8. Exports all figures and summary metrics.

---

## 4. Expected Outputs

After completion, all reproducible artifacts are written to:

- **Metrics & Tables:** `code/results/results_summary.json`
- **Trained Model:** `code/model/sensitivity_model.joblib`
- **Figures:** `code/figures/` (confusion matrices, SHAP beeswarm/bar/waterfall/force plots, latency breakdown, and cross-dataset comparisons)
