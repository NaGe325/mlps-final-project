# Michigan Power Outage Forecasting — Team Project

## Quick start

```bash
# 1. Put data files into data/ (see data/README.md)

# 2. Install dependencies
pip install lightgbm xarray netcdf4 numpy pandas matplotlib

# 3. Run EDA (fast, ~30s)
python src/eda.py

# 4. Run baselines (fast, ~1 min)
python src/run_baselines.py

# 5. Train LightGBM main model (SLOW: 8-25 min depending on machine)
python src/train_lgb.py
```

## Project structure

```
outage_project/
├── data/               # Course data files (NOT included — put your copies here)
├── src/                # All source code
│   ├── data_utils.py   # Shared data loading + eval utilities
│   ├── baselines.py    # 6 baseline forecasting models
│   ├── features.py     # Feature engineering (leak-free)
│   ├── run_baselines.py
│   ├── eda.py
│   └── train_lgb.py    # Main LightGBM model + rolling-origin eval
├── figures/            # All EDA and model figures (report-ready)
├── results/            # Submission CSVs + validation metrics
├── notebooks/          # (empty — for team's own exploration)
└── report/             # (empty — will hold report draft)
```

## Progress

- [x] Step 1: EDA (figures/fig1-8, src/eda.py)
- [x] Step 2: Baselines (8 baselines evaluated, saved submissions)
- [x] Step 3.1-3.2: Feature engineering + sanity tests
- [ ] Step 3.3: Run `python src/train_lgb.py` to get main model predictions
- [ ] Step 4: Policy recommendation (after Step 3.3)
- [ ] Step 5: Write final report
