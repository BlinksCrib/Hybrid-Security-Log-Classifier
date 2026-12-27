# Hybrid Security Log Classifier

Classifies security logs from different systems as normal activity or a type of attack. It combines natural language processing (TF-IDF and sentence embeddings) with features that describe behaviour, such as how many requests a machine made in the last minute.

This is the code for a final year cybersecurity project: *Hybrid NLP and Machine Learning Approach for Semantic Analysis and Classification of Heterogeneous Security Logs*.

## What it does

- **Reads six log types** into one common format: Apache access, Apache error, Linux auth, Linux audit, dnsmasq DNS and OpenVPN.
- **Masks identifying values** such as IP addresses, usernames and domains, so models learn what happened rather than who did it.
- **Groups similar messages** into templates with the Drain algorithm.
- **Predicts one of seven classes:** normal, network scan, web scan, web shell, privilege escalation, data exfiltration or VPN intrusion.
- **Compares 15 combinations:** five feature sets, each with Logistic Regression, Random Forest and XGBoost.
- **Includes a Streamlit dashboard** for uploading a log file and reviewing flagged lines.

## Results

Scores on the test network, for the best classifier (XGBoost) with each feature set. Macro-F1 averages all seven classes equally, and 1.0 is perfect.

| Features | Validation macro-F1 | Test macro-F1 | Attack lines caught | False alarms |
|---|---|---|---|---|
| TF-IDF | 0.623 | 0.616 | 99.73% | 0.09% |
| **Embeddings (selected)** | 0.682 | 0.659 | 99.73% | 0.09% |
| Structured | 0.572 | 0.528 | 99.83% | 0.10% |
| TF-IDF + embeddings | 0.630 | 0.642 | 99.81% | 0.07% |
| Hybrid (all three) | 0.656 | 0.684 | 99.89% | 0.49% |

The model is chosen by its validation score, which selected embeddings. The hybrid scored highest on the test network but raised more false alarms, so these results do not show that either is consistently better.

The selected model is strong on web scans, data exfiltration and privilege escalation (F1 above 0.93). It is weak on network scans (0.39) and web shells (0.29), and it detected no VPN intrusions. Scores for every combination and class are in `results/`.

## Setup

Developed with Python 3.14 on Windows. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

## Usage

```powershell
# 1. Download the labelled logs (a small part of each multi-GB dataset file)
.venv\Scripts\python.exe -m seclog.download

# 2. Train and compare all models, then save the one that did best on validation
.venv\Scripts\python.exe -m seclog.train

# 3. Classify a log file
.venv\Scripts\python.exe -m seclog.predict path\to\access.log --csv results.csv

# 4. Open the dashboard
.venv\Scripts\python.exe -m streamlit run app/dashboard.py

# Run the tests
.venv\Scripts\python.exe -m pytest
```

The first training run downloads the `all-MiniLM-L6-v2` embedding model. If training is interrupted, run the same command again and it continues from the last finished combination. If you change the code or data first, delete the `models/runs_*` folder.

Only load model files you trained yourself: `joblib` files can run code when opened.

## How it was evaluated

The data comes from four simulated company networks (testbeds). Models train on two (`russellmitchell`, `santos`), the best is chosen on a third (`wardbeck`), and the final scores come from a fourth (`harrison`).

Large groups of log lines are sampled, and scores are weighted back to the original line counts.

## Limitations

- The logs are simulated, and all four networks were attacked with a similar set of tools.
- Some attack classes have fewer than 50 lines per network, so their scores are uncertain.
- An attacker's VPN login looks much like a normal one, so single log lines are not enough to detect it reliably.
- Windows, firewall and other log formats are not supported.
- The test network was scored once before two improvements were made. Those improvements were chosen using validation errors only.
- Predictions are leads to investigate, not proof of an attack.

## Project structure

| Path | Contents |
|---|---|
| `src/seclog/` | Download, parsing, masking, features, training and prediction |
| `app/dashboard.py` | Streamlit dashboard |
| `tests/` | Unit tests |
| `results/` | Comparison table, scores by class and confusion matrix |

## Dataset

Landauer, M., Skopik, F., Frank, M., Hotwagner, W., et al., *AIT Log Data Set V2.0*, Zenodo, 2022. https://doi.org/10.5281/zenodo.5789064

The dataset is licensed under CC BY-NC-SA 4.0 (non-commercial, with credit) and is not included in this repository.
