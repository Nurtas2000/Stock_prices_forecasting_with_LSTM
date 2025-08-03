"""
Stock Price Forecasting System with LSTM+Attention, Transformer, and ARIMA
Author: Nurtas K
Date: 28.07.2025

Features:
- Multi-variate time series forecasting (OHLCV + Technical Indicators)
- Seq2Seq LSTM with Attention mechanism
- Transformer time series model
- ARIMA baseline
- Backtesting with Sharpe Ratio and RMSE metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, Concatenate, LayerNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import layers
import tensorflow as tf
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================== DATA LOADING & PREPROCESSING ====================
def load_data():
    """Load and preprocess stock price data"""
    data = pd.DataFrame([
     ['2023-01-03','AAPL',142.53,145.95,141.81,145.22,98734200,62.4,1.23,140.12,'Technology'],
['2023-01-04','AAPL',144.12,147.02,143.85,146.45,87562900,65.1,1.45,141.08,'Technology'],
['2023-01-05','AAPL',146.80,148.90,145.50,147.89,76432800,68.3,1.67,142.75,'Technology'],
['2023-01-06','AAPL',148.21,149.35,147.60,148.12,68921400,66.8,1.52,143.92,'Technology'],
['2023-01-09','AAPL',148.50,150.20,147.80,149.45,72345600,69.2,1.78,145.03,'Technology'],
['2023-01-10','AAPL',149.80,151.40,148.30,150.22,81234500,71.5,2.01,146.27,'Technology'],
['2023-01-11','AAPL',150.50,152.75,149.85,151.89,76543200,73.8,2.24,147.55,'Technology'],
['2023-01-12','AAPL',152.10,153.90,151.20,152.45,65432100,72.1,2.12,148.72,'Technology'],
['2023-01-13','AAPL',152.60,154.40,151.90,153.78,58901200,74.6,2.35,149.98,'Technology'],
['2023-01-17','AAPL',154.20,155.80,153.10,154.32,67890100,76.3,2.58,151.25,'Technology'],
['2023-01-18','AAPL',154.50,156.20,153.80,155.67,71234500,77.9,2.71,152.53,'Technology'],
['2023-01-19','AAPL',156.00,157.45,155.20,156.23,65432100,76.5,2.63,153.72,'Technology'],
['2023-01-20','AAPL',156.50,158.30,155.60,157.45,58901200,78.2,2.86,154.98,'Technology'],
['2023-01-23','AAPL',157.80,159.50,156.90,158.12,62345600,79.6,3.02,156.27,'Technology'],
['2023-01-24','AAPL',158.40,160.20,157.60,159.34,57890100,81.2,3.25,157.55,'Technology'],
['2023-01-25','AAPL',159.70,161.45,158.80,160.23,65432100,80.1,3.14,158.72,'Technology'],
['2023-01-26','AAPL',160.50,162.30,159.70,161.45,58901200,82.4,3.37,159.98,'Technology'],
['2023-01-27','AAPL',161.80,163.20,160.50,162.12,62345600,83.7,3.51,161.27,'Technology'],
['2023-01-30','AAPL',162.40,164.10,161.80,163.34,57890100,82.3,3.42,162.45,'Technology'],
['2023-01-31','AAPL',163.70,165.45,162.80,164.23,65432100,84.6,3.65,163.72,'Technology'],
['2023-02-01','MSFT',242.50,245.30,241.20,244.12,45678900,65.3,1.78,240.25,'Technology'],
['2023-02-02','MSFT',244.80,247.60,243.70,246.45,42345600,68.7,2.01,241.53,'Technology'],
['2023-02-03','MSFT',246.90,249.20,245.80,248.23,38901200,71.2,2.24,242.82,'Technology'],
['2023-02-06','MSFT',248.50,251.30,247.60,250.12,41234500,73.8,2.47,244.15,'Technology'],
['2023-02-07','MSFT',250.80,253.20,249.70,252.34,37890100,76.4,2.71,245.53,'Technology'],
['2023-02-08','MSFT',252.90,255.45,251.80,254.23,34567800,75.1,2.62,246.82,'Technology'],
['2023-02-09','MSFT',254.50,257.30,253.60,256.12,31234500,77.7,2.85,248.15,'Technology'],
['2023-02-10','MSFT',256.80,259.20,255.70,258.34,28901200,79.3,3.01,249.53,'Technology'],
['2023-02-13','MSFT',258.90,261.45,257.80,260.23,26567800,81.8,3.24,250.82,'Technology'],
['2023-02-14','MSFT',260.50,263.30,259.60,262.12,24234500,80.5,3.15,252.15,'Technology'],
['2023-02-15','MSFT',262.80,265.20,261.70,264.34,21901200,83.1,3.38,253.53,'Technology'],
['2023-02-16','MSFT',264.90,267.45,263.80,266.23,19567800,84.7,3.52,254.82,'Technology'],
['2023-02-17','MSFT',266.50,269.30,265.60,268.12,17234500,83.4,3.43,256.15,'Technology'],
['2023-02-21','MSFT',268.80,271.20,267.70,270.34,15901200,85.9,3.66,257.53,'Technology'],
['2023-02-22','MSFT',270.90,273.45,269.80,272.23,14567800,84.6,3.57,258.82,'Technology'],
['2023-02-23','MSFT',272.50,275.30,271.60,274.12,13234500,87.2,3.80,260.15,'Technology'],
['2023-02-24','MSFT',274.80,277.20,273.70,276.34,11901200,85.9,3.71,261.53,'Technology'],
['2023-02-27','MSFT',276.90,279.45,275.80,278.23,10567800,88.4,3.94,262.82,'Technology'],
['2023-02-28','MSFT',278.50,281.30,277.60,280.12,9234500,87.1,3.85,264.15,'Technology'],
['2023-03-01','TSLA',180.40,183.20,179.50,182.12,98765400,62.5,1.45,178.25,'Automotive'],
['2023-03-02','TSLA',182.80,185.60,181.70,184.45,92345600,65.9,1.68,179.53,'Automotive'],
['2023-03-03','TSLA',184.90,187.20,183.80,186.23,85901200,68.4,1.91,180.82,'Automotive'],
['2023-03-06','TSLA',186.50,189.30,185.60,188.12,79456700,71.0,2.14,182.15,'Automotive'],
['2023-03-07','TSLA',188.80,191.20,187.70,190.34,72901200,73.6,2.38,183.53,'Automotive'],
['2023-03-08','TSLA',190.90,193.45,189.80,192.23,66345600,72.3,2.29,184.82,'Automotive'],
['2023-03-09','TSLA',192.50,195.30,191.60,194.12,59790100,74.9,2.52,186.15,'Automotive'],
['2023-03-10','TSLA',194.80,197.20,193.70,196.34,53234500,77.5,2.76,187.53,'Automotive'],
['2023-03-13','TSLA',196.90,199.45,195.80,198.23,46678900,80.0,2.99,188.82,'Automotive'],
['2023-03-14','TSLA',198.50,201.30,197.60,200.12,40123400,78.7,2.90,190.15,'Automotive'],
['2023-03-15','TSLA',200.80,203.20,199.70,202.34,33567800,81.3,3.13,191.53,'Automotive'],
['2023-03-16','TSLA',202.90,205.45,201.80,204.23,27012300,83.9,3.37,192.82,'Automotive'],
['2023-03-17','TSLA',204.50,207.30,203.60,206.12,20456700,82.6,3.28,194.15,'Automotive'],
['2023-03-20','TSLA',206.80,209.20,205.70,208.34,13901200,85.2,3.51,195.53,'Automotive'],
['2023-03-21','TSLA',208.90,211.45,207.80,210.23,7345600,86.8,3.74,196.82,'Automotive'],
['2023-03-22','TSLA',210.50,213.30,209.60,212.12,7890100,85.5,3.65,198.15,'Automotive'],
['2023-03-23','TSLA',212.80,215.20,211.70,214.34,8234500,88.1,3.88,199.53,'Automotive'],
['2023-03-24','TSLA',214.90,217.45,213.80,216.23,8578900,86.8,3.79,200.82,'Automotive'],
['2023-03-27','TSLA',216.50,219.30,215.60,218.12,8923400,89.4,4.02,202.15,'Automotive'],
['2023-03-28','TSLA',218.80,221.20,217.70,220.34,9267800,88.1,3.93,203.53,'Automotive'],
['2023-03-29','TSLA',220.90,223.45,219.80,222.23,9612300,90.7,4.16,204.82,'Automotive'],
['2023-03-30','TSLA',222.50,225.30,221.60,224.12,9956700,89.4,4.07,206.15,'Automotive'],
['2023-03-31','TSLA',224.80,227.20,223.70,226.34,10301200,92.0,4.30,207.53,'Automotive']
       ], columns=['Date','Ticker','Open','High','Low','Close','Volume','RSI_14','MACD','EMA_20','Sector'])
    
    # Convert and clean data
    data['Date'] = pd.to_datetime(data['Date'])
    data = data.sort_values(['Ticker', 'Date'])
    
    # Create features
    for ticker in data['Ticker'].unique():
        ticker_data = data[data['Ticker'] == ticker]
        data.loc[data['Ticker'] == ticker, 'Daily_Return'] = ticker_data['Close'].pct_change()
        data.loc[data['Ticker'] == ticker, 'Volatility'] = ticker_data['Daily_Return'].rolling(5).std()
    
    # Normalize features
    features = ['Open','High','Low','Close','Volume','RSI_14','MACD','EMA_20','Daily_Return','Volatility']
    scaler = MinMaxScaler(feature_range=(0, 1))
    for ticker in data['Ticker'].unique():
        data.loc[data['Ticker'] == ticker, features] = scaler.fit_transform(
            data[data['Ticker'] == ticker][features])
    
    return data, features

# ==================== SEQUENCE GENERATION ====================
def create_sequences(data, features, seq_length=10, pred_length=3):
    """Create time series sequences for training"""
    sequences = []
    targets = []
    tickers = data['Ticker'].unique()
    
    for ticker in tickers:
        ticker_data = data[data['Ticker'] == ticker][features].values
        for i in range(len(ticker_data) - seq_length - pred_length):
            sequences.append(ticker_data[i:i+seq_length])
            targets.append(ticker_data[i+seq_length:i+seq_length+pred_length, 3])  # Close price
    
    return np.array(sequences), np.array(targets)

# ==================== LSTM + ATTENTION MODEL ====================
def build_lstm_attention_model(input_shape, pred_length):
    """Seq2Seq LSTM model with attention mechanism"""
    # Encoder
    encoder_inputs = Input(shape=input_shape)
    encoder_lstm = LSTM(64, return_sequences=True, return_state=True)
    encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)
    
    # Decoder
    decoder_inputs = Input(shape=(pred_length, input_shape[1]))
    decoder_lstm = LSTM(64, return_sequences=True)
    decoder_outputs = decoder_lstm(decoder_inputs, initial_state=[state_h, state_c])
    
    # Attention mechanism
    attention = Attention()([decoder_outputs, encoder_outputs])
    decoder_concat = Concatenate(axis=-1)([decoder_outputs, attention])
    
    # TimeDistributed dense layer for multi-step output
    outputs = layers.TimeDistributed(Dense(1))(decoder_concat)
    
    model = Model([encoder_inputs, decoder_inputs], outputs)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# ==================== TRANSFORMER MODEL ====================
def build_transformer_model(input_shape, pred_length, head_size=64, num_heads=4, ff_dim=4):
    """Transformer model for time series forecasting"""
    inputs = Input(shape=input_shape)
    x = inputs
    
    # Attention and normalization
    for _ in range(2):
        x = layers.MultiHeadAttention(
            key_dim=head_size, num_heads=num_heads, dropout=0.1)(x, x)
        x = layers.Dropout(0.1)(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        x = layers.Conv1D(filters=64, kernel_size=1, activation='relu')(x)
        x = layers.Dropout(0.1)(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
    
    # Global average pooling and output
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(pred_length)(x)
    
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# ==================== ARIMA BASELINE ====================
def arima_forecast(train_data, test_data, order=(5,1,0)):
    """ARIMA model for baseline comparison"""
    model = ARIMA(train_data, order=order)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=len(test_data))
    return forecast

# ==================== BACKTESTING ====================
def backtest(predictions, actuals, risk_free_rate=0.0):
    """Calculate performance metrics"""
    # Calculate returns from predictions
    returns = np.diff(actuals) / actuals[:-1]
    pred_returns = np.diff(predictions) / predictions[:-1]
    
    # RMSE
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    
    # Sharpe Ratio
    excess_returns = returns - risk_free_rate
    sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns)
    
    # Directional Accuracy
    correct_direction = np.sign(returns) == np.sign(pred_returns)
    directional_accuracy = np.mean(correct_direction)
    
    return {
        'RMSE': rmse,
        'Sharpe Ratio': sharpe_ratio,
        'Directional Accuracy': directional_accuracy
    }

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("=== Stock Price Forecasting System ===")
    
    # Load and prepare data
    print("\nLoading and preprocessing data...")
    data, features = load_data()
    
    # Create sequences
    seq_length = 10
    pred_length = 3
    X, y = create_sequences(data, features, seq_length, pred_length)
    
    # Train-test split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Build and train LSTM+Attention model
    print("\nTraining LSTM with Attention model...")
    lstm_attn_model = build_lstm_attention_model(
        input_shape=(seq_length, len(features)), 
        pred_length=pred_length)
    
    # Create decoder inputs (zeros for training)
    decoder_input_train = np.zeros((len(X_train), pred_length, len(features)))
    decoder_input_test = np.zeros((len(X_test), pred_length, len(features)))
    
    lstm_attn_model.fit(
        [X_train, decoder_input_train], y_train,
        validation_data=([X_test, decoder_input_test], y_test),
        epochs=50,
        batch_size=32,
        callbacks=[EarlyStopping(patience=5)]
    )
    
    # Build and train Transformer model
    print("\nTraining Transformer model...")
    transformer_model = build_transformer_model(
        input_shape=(seq_length, len(features)), 
        pred_length=pred_length)
    transformer_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[EarlyStopping(patience=5)]
    )
    
    # ARIMA baseline (univariate)
    print("\nRunning ARIMA baseline...")
    close_prices = data[data['Ticker'] == 'AAPL']['Close'].values
    split_arima = int(0.8 * len(close_prices))
    train_arima, test_arima = close_prices[:split_arima], close_prices[split_arima:]
    arima_pred = arima_forecast(train_arima, test_arima)
    
    # Evaluate models
    print("\n=== Evaluation Results ===")
    
    # LSTM+Attention evaluation
    lstm_pred = lstm_attn_model.predict([X_test, decoder_input_test])
    lstm_metrics = backtest(lstm_pred[:, -1], y_test[:, -1])
    print("\nLSTM with Attention:")
    for k, v in lstm_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Transformer evaluation
    transformer_pred = transformer_model.predict(X_test)
    transformer_metrics = backtest(transformer_pred[:, -1], y_test[:, -1])
    print("\nTransformer:")
    for k, v in transformer_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # ARIMA evaluation
    arima_metrics = backtest(arima_pred, test_arima)
    print("\nARIMA:")
    for k, v in arima_metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(y_test[:, -1], label='Actual')
    plt.plot(lstm_pred[:, -1], label='LSTM+Attention')
    plt.plot(transformer_pred[:, -1], label='Transformer')
    plt.title('Model Predictions vs Actual Prices')
    plt.xlabel('Time Step')
    plt.ylabel('Normalized Price')
    plt.legend()
    plt.savefig('model_comparison.png')
    plt.show()
    
    print("\n=== Forecasting Complete ===")
