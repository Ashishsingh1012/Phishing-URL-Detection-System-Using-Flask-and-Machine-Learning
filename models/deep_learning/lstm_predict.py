import os
import pickle

import numpy as np

# Safe path loading
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "lstm_model.h5")
tokenizer_path = os.path.join(BASE_DIR, "tokenizer.pkl")

model = None
tokenizer = None
max_len = 200
loading_error = None


def _load_components():
    global model, tokenizer, loading_error

    if model is not None and tokenizer is not None:
        return True

    try:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        globals()["pad_sequences"] = pad_sequences
    except Exception as exc:
        loading_error = str(exc)
        return False

    try:
        model = load_model(model_path)
        with open(tokenizer_path, "rb") as handle:
            tokenizer = pickle.load(handle)
        return True
    except Exception as exc:
        loading_error = str(exc)
        return False


def predict_lstm(url):
    if not url:
        return 0.0

    if not _load_components():
        return 0.0

    try:
        seq = tokenizer.texts_to_sequences([url])
        padded = globals()["pad_sequences"](seq, maxlen=max_len)
        prediction = model.predict(padded, verbose=0)[0][0]
        return float(prediction * 100)
    except Exception:
        return 0.0