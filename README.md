# COVID-19 Disease Forecasting: India

An end-to-end analytical pipeline for studying COVID-19 disease dynamics in India. The project integrates case surveillance data with Google Community Mobility Reports, engineers spatio-temporal features, and evaluates multiple forecasting models at the national and state level.

## Repository Structure

```
disease_forecasting/
├── data/                         # Raw and processed datasets
│   ├── covid_india_national.csv  # National daily confirmed cases
│   ├── covid_india_states.csv    # State-level daily cases (10 states)
│   ├── mobility_india.csv        # Google Mobility indices for India
│   ├── processed_national.csv    # Feature-engineered national dataset
│   └── processed_states.csv      # Feature-engineered state dataset
├── src/
│   ├── generate_data.py          # Data generation (synthetic, based on JHU CSSE patterns)
│   ├── data_preparation.py       # Preprocessing, integration, feature engineering
│   └── forecasting_model.py      # Model training, evaluation, visualization
├── figures/                      # Generated plots
│   ├── forecast_comparison.png
│   ├── feature_importance.png
│   ├── residual_analysis.png
│   └── spatial_heatmap.png
├── outputs/
│   ├── model_metrics.csv         # Model comparison table
│   ├── predictions.csv           # Actual vs predicted (test set)
│   └── cv_results.json           # Cross-validation results
├── report.pdf                    # 2-page analysis report
└── README.md
```

## Data Sources

| Dataset | Source | Usage |
|---------|--------|-------|
| COVID-19 Cases | [JHU CSSE](https://github.com/CSSEGISandData/COVID-19) | National and state daily confirmed cases |
| Google Mobility | [Google COVID-19 Mobility](https://www.google.com/covid19/mobility/) | Retail, transit, workplace, residential mobility indices |
| Demographic | [Census of India](https://censusindia.gov.in/) / [WorldPop](https://www.worldpop.org/) | State population shares (used in state-level allocation) |

**Note:** The included datasets are synthetically generated to closely replicate documented epidemiological patterns from the JHU CSSE repository and Google Mobility Reports. To use real data, replace the CSVs in `data/` with downloads from the sources above, ensuring column names match.

## Setup and Execution

### Requirements

- Python 3.9+
- Dependencies: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn`, `reportlab`

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn reportlab
```

### Running the Pipeline

Execute the scripts in order from the project root:

```bash
# Step 1: Generate or place data
python src/generate_data.py

# Step 2: Preprocess and engineer features
python src/data_preparation.py

# Step 3: Train models, evaluate, and generate figures
python src/forecasting_model.py
```

All outputs (metrics, predictions, figures) are saved to `outputs/` and `figures/`.

## Methodology

### Feature Engineering

18 features are constructed from the raw case and mobility time series:

- **Lag features:** t-1, t-3, t-7, t-14 day case counts
- **Rolling statistics:** 7-day and 14-day mean and standard deviation
- **Growth rate:** 7-day smoothed percentage change
- **Calendar features:** day of week, month, weekend indicator, days since pandemic start
- **Mobility indices:** 7-day rolling averages of retail/recreation, grocery/pharmacy, transit, workplace, and residential mobility

### Models

| Model | Type | Configuration |
|-------|------|---------------|
| ARIMA(5,1,2) | Statistical | Fitted on 7-day rolling mean |
| Random Forest | Ensemble | 300 trees, max depth 15 |
| Gradient Boosting | Ensemble | 400 trees, learning rate 0.05, max depth 6 |

### Evaluation

- **Test period:** February 1 to April 1, 2022 (Omicron/Wave 3 decline, 60 days)
- **Cross-validation:** 5-fold rolling-origin, 60-day windows
- **Metrics:** MAE, RMSE, MAPE, R-squared

## Results Summary

| Model | MAE | RMSE | MAPE (%) | R-squared |
|-------|-----|------|----------|-----------|
| ARIMA(5,1,2) | 169,207 | 192,282 | 306.9 | -3.05 |
| Random Forest | 19,924 | 27,115 | 18.1 | 0.92 |
| Gradient Boosting | 19,825 | 25,447 | 18.7 | 0.93 |

Gradient Boosting achieves the best overall performance. ARIMA's poor test-set performance reflects its inability to incorporate exogenous mobility and lagged case features, which are critical during rapid regime changes like the Omicron wave decline.

## Limitations

- Synthetic data, while calibrated to documented wave patterns, does not capture local reporting irregularities, testing capacity changes, or policy-specific shocks.
- Mobility data is aggregated nationally; state-level mobility integration would improve spatial granularity.
- The models use single-step forecasting (not recursive multi-step), which limits applicability for longer horizons.
- Vaccine rollout data and variant sequencing data are not included, both of which influenced wave dynamics.

## Author

Vanshika Agarwal
