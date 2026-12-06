# PSX Multimodal Deep-Fusion Price Prediction

This project predicts the next trading-day return of United Bank Limited (UBL) on the Pakistan Stock Exchange (PSX). It combines price history, technical indicators, quarterly fundamental information, and financial-news features in a multimodal machine-learning pipeline.

## Project structure

- [`multimodal-mlp-window.ipynb`](./multimodal-mlp-window.ipynb): final early-fusion multimodal MLP with a 30-trading-day price window and modality ablations.
- [`eda.py`](./eda.py): exploratory data analysis and data-quality checks for price, fundamental, and news data.
- [`requirements.txt`](./requirements.txt): minimal Python dependencies currently recorded for the analysis scripts.
- [`CONFIG.json`](./CONFIG.json): project configuration placeholder.

## Final dataset

The exported Kaggle dataset is version 3 and contains the following files:

| File | Description |
| --- | --- |
| `data/raw/UBL.csv` | Source UBL OHLCV price data. |
| `data/raw/UBL_fundamental_features.csv` | Source quarterly UBL fundamental features. |
| `data/artifacts/UBL/technical_indicators.csv` | Calculated TA-Lib indicators keyed by trading date. |
| `data/artifacts/UBL/news_features.csv` | Daily news sentiment, recency, and article-count features keyed by trading date. |
| `data/artifacts/UBL/ubl_fused_dataset.csv` | Final fused price, technical, fundamental, and news dataset with split and target columns. |
| `data/artifacts/UBL/ubl_fused_dataset_DICTIONARY.csv` | Column descriptions and modality metadata for the fused dataset. |
| `data/raw/ubl_news_clean.csv` | Cleaned and prepared UBL news articles used as the news-data source. |

The final notebook exports the fused dataset and its data dictionary, along with the technical and daily news feature tables. The complete final dataset is also published through the Kaggle Data Explorer.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Final integrated multimodal MLP and the project’s current consolidated implementation. |
| `feature/price-pipeline` | Price-only experiments, including an MLP, walk-forward evaluation, and multi-horizon prediction. |
| `feature/news-pipeline` | News cleaning and news-only MLP experiments, including walk-forward and multi-horizon evaluation. |
| `feat/fundamental-pipeline` | Fundamental-feature preparation and fundamental-only MLP experiments, including walk-forward and multi-horizon analysis. |

The feature branches provide modality-specific baselines and development history; `main` combines the modalities into the final model.

## PSX Forecast Lab dashboard

The dashboard uses the local artifact-backed API in `ubl_api.py`; it does not use the illustrative filler API in `backend/main.py`. Use a project virtual environment so the API's FastAPI and Starlette versions stay compatible. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn ubl_api:app --reload --port 8000
```

In a second terminal, serve the frontend with `python -m http.server 5500 --directory frontend`, then open `http://127.0.0.1:5500`.

Dataset Explorer reads the CSVs under `data/raw` and the stock-specific artifact folders. UBL, MARI, and MEBL are selectable in the dashboard. The stock-aware API endpoints accept a `stock` query parameter (for example, `/api/price?stock=MARI`), and `/api/dashboard/{stock}` returns each stock’s own model results. MARI uses its source price, fundamentals, and cleaned-news files plus its artifacts. MEBL currently has model artifacts and scored-news data but no raw OHLCV or fundamentals files; its price view uses actual closes from its walk-forward predictions, while unavailable fundamentals are explicitly shown as unavailable. Dataset Explorer supports column search, date and numeric filters, sorting, pagination, missing-value/date-coverage summaries, and filtered CSV downloads. Multi-horizon results are available for UBL through the dataset API as `ubl-multihorizon-rolling-predictions`, `ubl-multihorizon-rolling-summary`, `ubl-multihorizon-single-split-predictions`, and `ubl-multihorizon-single-split-summary`. Use `/api/datasets` to list them, `/api/datasets/{dataset_id}` for paginated JSON, and `/api/datasets/{dataset_id}/download` for CSV; they are also listed in the UBL Dataset Explorer. The UBL overview’s 1-, 5-, and 10-day horizon buttons load predictions from the rolling walk-forward or fixed-split CSV, according to the selected evaluation mode.

The branch notebooks' multi-horizon metrics are UBL-only modality experiments and are not results for the final fused model. MARI and MEBL walk-forward files support one-step historical evaluation only; they do not contain multi-day prediction series or describe the training and validation windows. Their `article_emb.npy` and `wf_rolling_predictions.png` outputs are not present, and feature importance has not been computed. The dashboard labels these gaps rather than displaying synthetic values.

## Final multimodal MLP window

The final notebook performs the following steps:

1. Cleans UBL OHLCV data and restricts it to the configured date range.
2. Creates log returns, price-change, moving-average, and volatility features.
3. Computes technical indicators with TA-Lib, including EMA, MACD, Parabolic SAR, Bollinger Bands, and stochastic oscillators.
4. Imputes selected fundamental values and merges the latest available filing backward onto each trading day to avoid look-ahead leakage.
5. Scores financial news with FinBERT, aggregates sentiment and recency features by trading day, and creates daily 768-dimensional news embeddings.
6. Builds a unified sample containing:
   - a 30-day price-feature window;
   - same-day technical features;
   - same-day fundamentals;
   - daily news and FinBERT features.
7. Predicts the next-day log return and evaluates chronological train, validation, and test splits without shuffling.
8. Exports intermediate feature files, the fused dataset, and a data dictionary to the configured working directory.

The checked-in notebook reports 1,176 cleaned trading days, 1,127 unified samples, and chronological splits of 774 training, 176 validation, and 177 test samples. It also supports modality ablation experiments so the contribution of price, technical, fundamental, and news inputs can be compared on identical rows.

## Data and execution

The notebook is configured for the Kaggle input paths shown in its configuration cell. Provide the source and cleaned files listed in the final dataset, or update those paths before running:

- `UBL.csv`
- `UBL_fundamental_features.csv`
- `ubl_news_clean.csv`

Running the notebook exports `technical_indicators.csv`, `news_features.csv`, `ubl_fused_dataset.csv`, and `ubl_fused_dataset_DICTIONARY.csv` to the configured working directory. Copy UBL model artifacts into `data/artifacts/UBL/` and MARI model outputs into `data/artifacts/MARI/` for the dashboard. These exported tables make up the reusable final dataset.

Run the notebook in Jupyter or Kaggle after installing the required modeling and feature-extraction packages, including TensorFlow, scikit-learn, TA-Lib, PyTorch, Transformers, pandas, and NumPy. The notebook caches FinBERT article scores and embeddings so subsequent runs can reuse them.

## Notes

- The target is the next trading day’s log return, `ln(CLOSE[t+1] / CLOSE[t])`; a positive target indicates an increase. Implied next-day close is `CLOSE[t] * exp(predicted_return)`. The calculation and evaluation use the unrounded prediction; no rounding is applied before metrics are computed.
- The chronological split is based on the date being predicted.
- Fundamental and news joins are causal: only information available on or before the relevant trading day is used.
- Input datasets and generated feature caches are not committed to this repository.
