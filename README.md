<p align="center">
	<img src="SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png" alt="StatsBomb" width="420">
</p>

# Spatial xG Model

An experimental Expected Goals (xG) model built with **StatsBomb Open Data** and
StatsBomb 360 freeze-frame data. The project extends conventional distance and
angle features with spatial context such as defender obstruction, goalkeeper
positioning, pressure, nearby players and assist characteristics.

This is an independent research project. It is not produced, sponsored or
endorsed by StatsBomb.

## What it does

- Extracts shot, event and freeze-frame information with `statsbombpy`.
- Builds spatial features with `shapely`, including the unobstructed shooting
	angle and players inside the shooting cone.
- Trains an `XGBClassifier` on `dataset_xg_male.csv`.
- Applies the trained model to the men's Euro, men's World Cup and women's CSV
	datasets, then compares results with the StatsBomb xG benchmark.

## Results

The model is trained on the men's Euro dataset, so the two datasets below were
not used to fit it. The baseline always predicts the training goal rate (9.9%).

| Dataset | Shots | Model | Brier | Log loss | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Men's World Cup | 1,446 | Spatial xG | 0.087 | 0.295 | 0.826 |
| | | StatsBomb xG | 0.083 | 0.285 | 0.838 |
| | | Constant rate | 0.112 | 0.387 | 0.500 |
| Women's Euro | 1,714 | Spatial xG | 0.085 | 0.291 | 0.812 |
| | | StatsBomb xG | 0.082 | 0.277 | 0.836 |
| | | Constant rate | 0.103 | 0.362 | 0.500 |

Lower is better for Brier score and log loss, higher is better for ROC AUC. The
model clearly improves on the constant baseline, while StatsBomb xG scores
better on all three metrics.

![Calibration by predicted xG decile](docs/calibration.png)

In total the model predicts fewer goals than were scored on both datasets
(169.1 vs 185 at the World Cup, 186.6 vs 200 at the Women's Euro). The
calibration plot shows most of the gap in the mid-range bins (roughly 0.1–0.2
xG), where the actual goal rate sits above the prediction.

## Repository contents

| File | Purpose |
| --- | --- |
| `dataset_extractor.py` | Extracts and engineers shot-level datasets. |
| `xG_computation.py` | Trains and saves `xg_spatial_model_male.pkl`. |
| `data_analysis.py` | Scores the datasets and prints a comparison table plus a per-dataset calibration report (reliability bins + Brier score). |
| `grid_search.py` | Searches model hyperparameters (`RandomizedSearchCV` over depth, learning rate, subsampling and explicit regularization — `gamma`, `min_child_weight`, `reg_lambda`/`reg_alpha`, `colsample_bytree`). |
| `model_config.py` | Stores the selected hyperparameters. |
| `webapp/` | Flask web app (Explorer + Dashboard) — see [Web app](#web-app) below. |
| `dataset_xg_*.csv` | Prepared datasets used by the pipeline. |
| `competitions.csv` | Competition and season selections. |

## Requirements

Python 3.10 or newer is recommended. Install the packages used by the scripts:

```bash
python -m pip install pandas shapely statsbombpy xgboost scikit-learn joblib flask
```

## Usage

Run the commands from the repository root:

```bash
python dataset_extractor.py
python xG_computation.py
python data_analysis.py
```

## Web app

🔗 **Live demo:** [spatial-xg-model.onrender.com](https://spatial-xg-model.onrender.com)
(hosted on Render's free tier — it sleeps after inactivity, so the first
request after a while can take 30–60s to wake up)

Everything for the web app — `app.py`, `templates/`, `static/` — is packaged
under `webapp/`, separate from the ML pipeline scripts at the repository
root. It serves two pages:

- **Explorer** (`/`) — click a football pitch to place a shot, drag on
  defenders and a goalkeeper, tweak the shot/assist details, and the app
  calls `xg_spatial_model_male.pkl` to compute a live xG value. The feature
  engineering reuses the same distance/angle and unobstructed-shooting-angle
  formulas as `dataset_extractor.py`, so predictions stay consistent with how
  the training data was built.
- **Dashboard** (`/dashboard`) — a visual version of what `data_analysis.py`
  prints on the CLI: per-dataset KPI cards, a conversion-rate comparison
  chart (real vs. our model vs. StatsBomb), and the full comparison table.

```bash
python webapp/app.py
```

Then open http://127.0.0.1:5000 in a browser. `webapp/app.py` imports
`data_analysis.py` from the project root, so run it from anywhere — paths are
resolved relative to the repository, not the working directory. The Explorer
requires `xg_spatial_model_male.pkl` to already exist (see Usage above); the
Dashboard additionally requires the three `dataset_xg_*.csv` files used by
`data_analysis.py`.

The extraction step may require network access to StatsBomb Open Data. The
training step writes a local model file, which is intentionally not part of the
data attribution.

## Data source and attribution

Data used in this project comes from **StatsBomb Open Data**, including selected
StatsBomb 360 matches. If you reuse or publish analysis based on these data,
credit StatsBomb and retain this attribution:

> Data provided by StatsBomb. Used under the StatsBomb Open Data Terms & Conditions.

The official terms permit the data to be used for research and genuine interest
in football analytics. Review the current terms before redistributing data or
using the project commercially:

- [StatsBomb Open Data repository and terms](https://github.com/statsbomb/open-data)
- [StatsBomb Media Pack](https://statsbomb.com/media-pack/)
- [StatsBomb Open Data licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf)

The StatsBomb logo above is included for source attribution and follows the
project's use of the official Media Pack asset. StatsBomb names, logos and
trademarks remain the property of their respective owners.

## Limitations

This model is an independent experiment, not an official StatsBomb model. The
datasets, competitions and available 360 freeze frames are limited to the
matches exposed by StatsBomb Open Data. Reported results should therefore not be
treated as production-grade probabilities or as representative of all football.
