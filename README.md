# CineSparse — Phase 2
**Hybrid Neural Movie Recommendation Under Sparse User-Item Interactions**  
CS455 Deep Learning | Fall 2026  
Muhammad Hasaan (233537) · Talha bin Naseer Bodla (233509)

## Start here (Windows)
1. Extract the ZIP to a normal folder such as Desktop\CineSparse. Do not run the project inside the ZIP.
2. Install Python 3.11 or 3.12 (64-bit) from https://www.python.org/downloads/ and check **Add Python to PATH** during installation.
3. The MovieLens files (ratings.dat, movies.dat, users.dat, and README) are included in the project's `data` folder. This repository's copy was included with separate permission; the dataset's original license still applies to any further redistribution or commercial use.
4. Double-click `setup.bat` once. It creates an isolated Python environment and installs CPU PyTorch and the other dependencies. Internet is required for installation.
5. Double-click `run_app.bat`. Streamlit opens at http://localhost:8501. Set a user ID, model and retained training fraction in the sidebar.
6. For the REST API, double-click `run_api.bat` in a separate window. Open http://localhost:8000/docs and try GET /recommend/{user_id}. Use user 1, model hybrid, level 10 or 100, k 10.

The included checkpoints permit inference without retraining. If a console closes with an error, open Command Prompt in the project folder and run the same .bat file to see the message.

## Terminal setup (macOS/Linux or Windows PowerShell)
Create and activate an environment:
```text
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```
On macOS, install torch normally with `python -m pip install torch` if the CPU index is not compatible.

```bash
python -m streamlit run app.py
# In a second terminal with environment active:
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Sample URLs:
* http://localhost:8000/health
* http://localhost:8000/models
* http://localhost:8000/recommend/1?model=hybrid&level=10&k=10
* http://localhost:8000/docs — Swagger interactive documentation

The API returns the selected model, retained fraction, full positive training history count, score type, and ordered recommendations. Scores are logits (or popularity counts), not calibrated probabilities. The two users lacking positive training feedback receive a popularity fallback. The demo filters the **original training-rated movies**, not future ratings.

## Reproduce the experiment
The submitted experiment uses four epochs maximum (patience 2 for sampled validation NDCG), three seeds at each reduced training level (42, 123, 777), and seed 42 at 100%. Hyperparameter candidates are fitted only on 10% of training positives with seed 42. Once validation selects the configuration, all comparisons/ablations are trained and frozen before test scoring. The evaluation ranks the full catalogue, masking recorded movies except each user's current held-out positive targets. All methods share these masks and data splits.

```bash
python train.py --data data --max-epochs 4 --threads 4
python -m unittest discover -s tests -v
python plot_results.py
```

CAUTION: training without `--resume` overwrites the experimental CSVs and checkpoints. Copy this project before a rerun. `--resume` reuses finished runs with the same configuration; use only if you have not changed the code, data or arguments. On different PyTorch versions/hardware, tiny numeric differences are possible. The project was executed on CPU.

The notebook `CineSparse_Phase2.ipynb` provides a guided workflow through the same reproducible modules; no duplicate implementation.

## Project structure
- `data_pipeline.py` — data checks, metadata, chronological split, sparsity and negative sampling.
- `models.py` — biased matrix factorization, NeuMF, Hybrid NeuMF and ablation variants; equivalent efficient full-catalogue scoring.
- `train.py` — sampled BCE loss, optimizer variations, ranking-based validation, checkpointing and full test evaluation.
- `recommender.py` — shared inference with training-history exclusion and fallback.
- `api.py` — FastAPI application; `app.py` — Streamlit frontend.
- `checkpoints/` — best validation weights and training configurations for each learned run.
- `results/` — split counts, hashes, tuning trials, selected configuration, epoch losses, test metrics, figures and verification logs.
- `tests/` — automated tests for data integrity, splits, negative sampling, model inference and API.
- `Phase_2_Report.pdf` — method, quantitative results, limitations and deployment.

## Dataset acknowledgement
F. Maxwell Harper and Joseph A. Konstan (2015), The MovieLens Datasets: History and Context, ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. DOI: 10.1145/2827872. GroupLens, University of Minnesota. No endorsement implied. The supplied dataset's original license applies; obtain appropriate permission before further redistribution or commercial use.
