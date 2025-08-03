import pytest
from src.core.lstm_attention import build_lstm_attention_model
from src.core.transformer import build_transformer_model
import numpy as np

def test_lstm_attention_shapes():
    model = build_lstm_attention_model((10, 8), 3)
    x_encoder = np.random.rand(1, 10, 8)
    x_decoder = np.random.rand(1, 3, 8)
    output = model.predict([x_encoder, x_decoder])
    assert output.shape == (1, 3, 1)

def test_transformer_shapes():
    model = build_transformer_model((10, 8), 3)
    x = np.random.rand(1, 10, 8)
    output = model.predict(x)
    assert output.shape == (1, 3)
