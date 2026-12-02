# DemandCast — Sales & Demand Forecasting System

Daily demand forecasts for 1,115 Rossmann drugstores, 4–12 weeks ahead, with prediction intervals, a fair comparison of five forecasting models and an inventory order planner, delivered as a Streamlit dashboard.

**Live Demo:** [ADD_ACTUAL_STREAMLIT_URL]
**Demo Video:** [ADD_ACTUAL_LOOM_OR_YOUTUBE_URL]
**GitHub Repository:** [ADD_ACTUAL_GITHUB_REPOSITORY_URL]

![Overview](assets/screenshots/01_overview.png)

---

## Business problem

Retailers lose money in two opposite ways. **Overstock** ties up cash and shelf space. **Understock** means empty shelves, lost sales and unhappy customers. Both come from guessing next month's demand. DemandCast replaces the guess with a forecast, a range around it, and a suggested order quantity.

## Project objectives

- Forecast daily sales per store for the next 4–12 weeks.
- Show how uncertain each forecast is.
- Compare baselines, statistical models and machine learning honestly, with time-based validation and no leakage.
- Turn forecasts into order recommendations.
- Ship a dashboard that loads precomputed results and deploys on Streamlit Community Cloud.

## Key features

- Five models: naive, seasonal naive, SARIMA, Prophet and a global LightGBM model
- Expanding-window walk-forward backtest (3 folds × 28 days) plus an untouched 42-day holdout
- Leakage tests built into the notebook (features, baselines and recursive forecasts)
- 84-day forecasts for every store with calibrated 90% prediction intervals
- Inventory planner with safety stock from cumulative forecast-error calibration
- Bonus: bottom-up totals by store type and chain, plus a promotion what-if scenario
- Experimental Ramadan / Eid features, tested rather than assumed

## Dataset

[Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data) (Kaggle).

| File | Contents |
|---|---|
| `train.csv` | 1,017,209 daily records, 1,115 stores, 2013-01-01 to 2015-07-31: sales, customers, open, promo, state / school holiday |
| `test.csv` | the planned open / promo calendar for 2015-08-01 to 2015-09-17 (no sales, never used for evaluation) |
| `store.csv` | store type, assortment level, competition distance, Promo2 details |

**How this differs from a store × item dataset.** Rossmann has no product level and records **revenue**, not units. So each forecasting series is a store, "product categories" are replaced by **store demand groups** (low / medium / high, computed from training data only), and the inventory planner takes an average unit price to convert revenue into units.

**Data quality notes.** There are no duplicates and no missing values in core columns. 180 stores have no records for July–December 2014 (refurbishment); that gap is kept as missing, not filled with zeros. Closed days always have zero sales.

## Technology stack

Python · pandas · NumPy · statsmodels · Prophet · LightGBM · holidays · scikit-learn · Matplotlib · Seaborn · Plotly · joblib · Jupyter · Streamlit

## Project architecture

```mermaid
flowchart LR
    A[Kaggle CSVs<br>data/] --> B[DemandCast.ipynb]
    F[forecasting.py<br>features · models · metrics<br>intervals · inventory] --> B
    B --> C[artifacts/<br>forecasts · metrics · calibration<br>history · model]
    C --> D[app.py<br>Streamlit dashboard]
    F --> D
    D --> E[Streamlit Community Cloud]
```

The notebook does all the heavy work once. The app only reads `artifacts/`, so it never trains or downloads anything on startup.

## Time-series forecasting methodology

| Model | How it works | Scope |
|---|---|---|
| Naive | last open-day sales value, repeated | all stores |
| Seasonal naive | same weekday from the most recent week (s = 7) | all stores |
| SARIMA | (p,d,q)(P,1,Q,7) with known open / promo / holiday inputs, order chosen per store by AIC from 3 candidates | 6 representative stores |
| Prophet | trend + weekly + yearly seasonality + holidays + promo / Ramadan regressors, trained on open days | 6 representative stores |
| LightGBM | one global model for all stores, log target, recursive 1-day-at-a-time forecasting | all stores |

Every model forecasts **0 on planned closed days**. The opening and promotion calendar is decided in advance, so it's a legitimate known input. Future sales are never used.

Diagnostics in the notebook: STL decomposition (daily and weekly), ADF tests on each representative store (all stationary at 5%, while weekly seasonal differencing is still used), and ACF / PACF to justify the SARIMA candidates.

## Feature engineering

- **Lags:** 1, 7, 14, 28, 56 and 364 days (364 = one year back on the same weekday)
- **Rolling stats on open-day sales:** mean (7/14/28), std (7/28), min / max (28), plus the same-weekday mean over 4 weeks. All are shifted (they use only days before the target) and computed per store.
- **Calendar:** weekday, day of month, month, year, ISO week, quarter, weekend flag, sin/cos encodings
- **Known inputs:** open, promo, promo yesterday / tomorrow, public holiday, holiday tomorrow
- **Store attributes:** id, type, assortment, competition distance
- **Experimental Islamic calendar:** Ramadan, Eid-ul-Fitr, Eid-ul-Adha, days to next / since last Eid. Eid dates come from the `holidays` package's Pakistan calendar, and Ramadan is approximated as the 30 days before Eid-ul-Fitr. The stores are in Germany, so these were tested: removing them changed WAPE by only 0.05 points (7.48% vs 7.54%), so they make no meaningful difference.

## Walk-forward backtesting

| Split | Training | Forecast window |
|---|---|---|
| Fold 1 | 2013-01-01 → 2015-03-27 | 2015-03-28 → 2015-04-24 |
| Fold 2 | 2013-01-01 → 2015-04-24 | 2015-04-25 → 2015-05-22 |
| Fold 3 | 2013-01-01 → 2015-05-22 | 2015-05-23 → 2015-06-19 |
| **Holdout** | 2013-01-01 → 2015-06-19 | 2015-06-20 → 2015-07-31 |

Models are selected on the folds only. The holdout is used once, for final accuracy and interval coverage. Assertions in the notebook check that training always ends before validation starts.

## Model comparison

Results come from executing `DemandCast.ipynb` (fast mode); the source is `artifacts/model_metrics.csv`. Metrics cover open days only. WAPE is the selection metric.

**Common benchmark: all five models on the same 6 representative stores (backtest, 3 folds)**

| Model | MAE | MAPE (%) | sMAPE (%) | WAPE (%) | vs seasonal naive | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 1,685 | 21.71 | 23.49 | 22.55 | −5.6% | 0.05 |
| Seasonal naive | 1,595 | 20.16 | 22.65 | 21.35 | – | 0.05 |
| SARIMA | 989 | 14.45 | 13.78 | 13.85 | +35.1% | 9.1 |
| Prophet | 995 | 14.68 | 13.89 | 13.92 | +34.8% | 2.7 |
| **LightGBM** | **663** | **8.64** | **8.71** | **8.88** | **+58.4%** | 112 |

**All 1,115 stores: scalable models only (reported separately: different stores)**

| Model | Backtest WAPE (%) | Holdout WAPE (%) | Holdout vs seasonal naive |
|---|---:|---:|---:|
| Naive | 24.48 | 23.25 | −9.3% |
| Seasonal naive | 22.97 | 21.27 | – |
| **LightGBM** | **8.64** | **9.45** | **+55.6%** |

Training time is the total over the 3 folds. SARIMA and Prophet times cover 6 stores; LightGBM's covers one global model per fold for all 1,115 stores. Timings depend on the machine.

**Best benchmark model:** LightGBM. **Production model:** LightGBM, the lowest all-store WAPE among models that scale. Seasonal naive is the documented fallback.

## Prediction intervals

- SARIMA: model-based intervals. Prophet: its own uncertainty simulation.
- LightGBM (deployed): **empirical ratio calibration**. The 5th / 95th percentiles of `actual ÷ forecast` from out-of-sample backtests, per forecast week, multiply the point forecast. Bounds are always non-negative and `lower ≤ forecast ≤ upper`.
- **Honest result:** on the untouched holdout, nominal 90% intervals covered **81%** of days for LightGBM (all stores), 88% for SARIMA, 82% for Prophet and 68% for seasonal naive. They are somewhat too narrow, so the deployed intervals were recalibrated with holdout errors as well. Days 43–84 reuse the last calibrated week and are labelled approximate.

## Inventory recommendation methodology

```
Protection period   = lead time + review period
Expected demand     = sum of daily forecasts over the protection period
Safety stock        = expected demand × (calibrated cumulative ratio at the service level − 1)
Target stock        = expected demand + safety stock
Inventory position  = current + incoming − backorders
Suggested order     = ceil(max(0, target − position))
```

The **cumulative ratio** is the quantile of `sum(actual) ÷ sum(forecast)` over the first L days of past forecasts (L = 1…42). That's more realistic than adding up daily upper bounds, which overstates risk. The planner warns about stockout risk, overstock, and protection periods beyond the forecast or calibration range. It's decision support, not a guaranteed optimal order.

## Dashboard screenshots

| | |
|---|---|
| ![Forecast](assets/screenshots/02_demand_forecast.png) | ![Performance](assets/screenshots/03_model_performance.png) |
| ![Inventory](assets/screenshots/04_inventory_planner.png) | ![Scenarios](assets/screenshots/05_scenarios.png) |

## Project folder structure

```
DemandCast/
├── DemandCast.ipynb          # full workflow (Colab-ready), executed with outputs
├── app.py                    # Streamlit dashboard
├── forecasting.py            # reusable functions (notebook + app)
├── requirements.txt          # app dependencies
├── README.md
├── DEMO_SCRIPT.md            # 2–3 minute video script
├── .gitignore
├── .streamlit/config.toml    # theme
├── data/README.md            # how to download the Kaggle files
├── artifacts/                # outputs read by the app
│   ├── historical_sales.csv.gz      # last 365 days per store
│   ├── chain_daily_sales.csv        # aggregated daily chain totals
│   ├── forecasts.csv.gz             # 84-day forecasts, all stores
│   ├── model_metrics.csv
│   ├── category_metrics.csv
│   ├── store_demand_groups.csv
│   ├── benchmark_predictions.csv.gz
│   ├── cumulative_calibration.csv
│   ├── feature_importance.csv
│   ├── lightgbm_model.joblib
│   └── metadata.json
└── assets/screenshots/
```

## Local installation

```bash
git clone [ADD_ACTUAL_GITHUB_REPOSITORY_URL]
cd DemandCast-Sales-Demand-Forecasting
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The repo already contains the artifacts, so the dashboard works without the Kaggle data.

## Notebook execution (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zillerehman-dev/DemandCast-Sales-Demand-Forecasting/blob/main/DemandCast.ipynb)
*(the badge works once the repo is pushed under that name)*

1. **Get the data.** Download `rossmann-store-sales.zip` from the [Kaggle competition page](https://www.kaggle.com/competitions/rossmann-store-sales/data); you must accept the rules first.
2. **Open the notebook in Colab.** Use the badge, or go to colab.research.google.com → File → Upload notebook → `DemandCast.ipynb`. A standard CPU runtime is enough.
3. **Run all** (Runtime → Run all). The Section 2 cells:
   - install `prophet`, `lightgbm`, `holidays` and `statsmodels`;
   - get `forecasting.py`, by cloning the repo if you set `REPO_URL`, otherwise by asking you to upload the file;
   - ask you to upload `rossmann-store-sales.zip` and unzip it into `data/`. Set `DATA_SOURCE = "drive"` to read it from Google Drive (`MyDrive/rossmann-store-sales.zip`), or `"kaggle_api"` to download it with your `kaggle.json`.
4. Fast mode (`MODE = "fast"`, the default) took about 4.5 minutes on a 2-core machine; expect about 5 minutes on Colab. `MODE = "full"` uses more boosting rounds, longer SARIMA history and 12 benchmark stores.
5. The **last cell downloads `DemandCast_artifacts.zip`**. Colab's disk is wiped when the runtime stops, so keep this file. Unzip it into your project so `artifacts/` sits next to `app.py`, then commit and push. Set `SAVE_TO_DRIVE = True` to keep a copy in Drive too.

The notebook also runs in local Jupyter (the Colab-only steps skip themselves):

```bash
pip install -r requirements.txt
pip install matplotlib seaborn scikit-learn statsmodels prophet lightgbm holidays joblib jupyter
# unzip train.csv, test.csv, store.csv into data/
jupyter notebook DemandCast.ipynb
```

## Streamlit deployment

1. Create a new public GitHub repository named `DemandCast-Sales-Demand-Forecasting` (no README, so the first push is clean).
2. Push the project (commands below). Check on GitHub that `artifacts/` was uploaded.
3. Open https://share.streamlit.io and sign in with GitHub.
4. Click **Create app** and choose to deploy from a GitHub repository.
5. Repository: `<your-username>/DemandCast-Sales-Demand-Forecasting`, branch: `main`.
6. Main file path: `app.py`.
7. Under **Advanced settings**, choose Python **3.12**.
8. Click **Deploy** and wait for the dependencies to install.
9. Open **Manage app** (bottom right) to read the logs if anything fails.
10. Open the public URL and click through every page.
11. Paste the URL into the **Live Demo** line at the top of this README and push again.

```bash
cd DemandCast
git init
git add .
git commit -m "DemandCast: sales and demand forecasting system"
git branch -M main
git remote add origin https://github.com/zillerehman-dev/DemandCast-Sales-Demand-Forecasting.git
git push -u origin main
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | The package is missing from `requirements.txt`. The app needs only streamlit, pandas, numpy and plotly. Don't import training libraries in `app.py`. |
| "Some artifacts are missing" | `artifacts/` wasn't pushed. Run `git add artifacts -f`, commit and push. Check that `.gitignore` doesn't exclude it. |
| Incorrect file paths | The app builds paths from `Path(__file__)`. Keep `app.py`, `forecasting.py` and `artifacts/` in the repo root. |
| Dependency conflicts | Use the version ranges in `requirements.txt`; choose Python 3.12 in Advanced settings. |
| Memory limits | The app loads about 4 MB of compressed CSVs. If you add data, keep `historical_sales` trimmed. |
| Model serialization errors | The app doesn't load `lightgbm_model.joblib`. If you do load it elsewhere, use the same LightGBM version that saved it (recorded in `metadata.json`). |
| App won't start | Read the log under **Manage app**, run `streamlit run app.py` locally, then **Reboot app**. |

## Project limitations

- Sales are revenue, not units, and there's no product level.
- The future opening / promo plan beyond `test.csv` (48 of 84 days) comes from each store's usual weekly pattern, the 14-day promo cycle and nationwide German holidays.
- SARIMA and Prophet were benchmarked on 6 stores only.
- Holdout interval coverage (81%) was below the nominal 90%.
- Forecasts start at the dataset's end (31 July 2015); they aren't live forecasts.

## Data terms

Kaggle competition data comes with competition rules that you accept on download. The raw CSVs are excluded via `.gitignore`. `artifacts/` contains derived data: one year of daily sales per store, aggregated chain totals and forecasts. **Check the rules on the competition page before making the repository public.** If redistribution isn't allowed, keep the repository private or replace `historical_sales.csv.gz` with aggregates only.

## Future improvements

- More backtest folds across the whole year (especially December) for better-calibrated intervals
- Quantile LightGBM or conformal prediction per store group
- Regional school holidays and weather data
- Hierarchical reconciliation (for example MinT) for calibrated store-type and chain intervals
- Automatic detection of store refurbishments and level shifts

## Author

**[YOUR_NAME]**
GitHub: https://github.com/zillerehman-dev · LinkedIn: https://www.linkedin.com/in/zillerehman05/

## Learning resources

- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*: https://otexts.com/fpp3/
- statsmodels time series: https://www.statsmodels.org/stable/tsa.html
- Prophet quick start: https://facebook.github.io/prophet/docs/quick_start.html
- LightGBM docs: https://lightgbm.readthedocs.io/en/stable/
- Streamlit docs: https://docs.streamlit.io/
