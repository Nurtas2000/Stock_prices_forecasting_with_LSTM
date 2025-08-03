# Stock Price Forecasting with LSTM + Attention



Advanced time series forecasting system featuring:
- **LSTM + Attention**: For capturing temporal dependencies
- **Transformer**: Multi-head self-attention
- **ARIMA**: Statistical baseline
- **Backtesting**: Sharpe Ratio, RMSE, Directional Accuracy

## Features
- **Multi-variate Input**: OHLCV + Technical Indicators
- **Multi-step Forecasting**: Predict 3 days ahead
- **Model Interpretability**: Attention weight visualization
- **Production-Ready**: Flask API endpoint included

## Usage
```bash
# Train models and evaluate
python src/train.py

# Start forecasting API
python src/api/app.py

# Run backtesting simulation
python src/backtesting/simulate.py
```

## Project Structure
```
├── data/
│   ├── raw/               # Original CSV/JSON datasets
│   └── processed/         # Normalized time series
├── models/
│   ├── saved_models/      # H5/Pickle files
│   └── predictions/      # Forecast results
├── src/
│   ├── core/              # LSTM/Transformer/ARIMA
│   ├── api/               # FastAPI/Flask
│   ├── backtesting/       # Sharpe Ratio calculations
│   └── utils/             # Data loaders
├── tests/                 # Unit tests
└── notebooks/             # Experimental Jupyter notebooks
```

## Documentation
- [Model Architecture](docs/ARCHITECTURE.md)
- [API Endpoints](docs/API.md)
- [Data Dictionary](docs/DATA.md)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nurtas2000/stock-forecasting)
