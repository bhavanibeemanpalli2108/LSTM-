# LSTM Next-Word Prediction

A **beginner-friendly, end-to-end Machine Learning project** that trains an LSTM neural network to predict the next word in a sentence. The model is trained on the public-domain *Tiny Shakespeare* dataset and exposed through both a CLI training script and a Streamlit web interface.

---

## Project Overview

Given a seed sentence like `"to be or not to"`, the model predicts the most likely next word — e.g. `"be"`.

The project covers the full ML workflow:
1. **Data loading** — automatic download of the Tiny Shakespeare corpus
2. **Preprocessing** — cleaning, tokenizing, n-gram sequence generation, padding
3. **Model building** — Embedding → LSTM → Dense → Softmax
4. **Training** — with EarlyStopping and ModelCheckpoint callbacks
5. **Inference** — `predict_next_word()` function
6. **Web app** — Streamlit interface for interactive prediction

---

## Folder Structure

```
NextWordPrediction/
├── data/                   # Downloaded corpus (auto-created)
│   └── shakespeare.txt
├── notebooks/              # Jupyter notebooks (optional exploration)
├── src/                    # All Python source modules
│   ├── __init__.py
│   ├── data_loader.py      # Downloads / reads the text corpus
│   ├── preprocessing.py    # Cleans, tokenizes, builds sequences
│   ├── model.py            # Defines and compiles the LSTM model
│   ├── train.py            # Training loop with callbacks
│   ├── predict.py          # Inference — predict_next_word()
│   └── utils.py            # Shared helpers (save/load tokenizer, history)
├── models/                 # Saved model & tokenizer (auto-created)
│   ├── lstm_model.keras
│   ├── best_model.keras
│   ├── tokenizer.pkl
│   └── training_history.json
├── app.py                  # Streamlit web application
├── main.py                 # Training entry point
├── requirements.txt        # Pinned Python dependencies
└── README.md               # This file
```

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.10 or 3.11 |
| pip         | 23+ |

> **Windows users:** if you have both Python 3.x and Python 2.x, use `python3` and `pip3`.

---

## Setup

### 1. Clone / download the project

```bash
git clone <repo-url>
cd NextWordPrediction
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Activate — Windows
venv\Scripts\activate

# Activate — macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training the Model

```bash
python main.py
```

What happens:
- The Tiny Shakespeare dataset (~1 MB) is downloaded automatically to `data/shakespeare.txt` on the first run.
- Text is cleaned, tokenized, and converted into n-gram sequences.
- The LSTM model is trained for up to 20 epochs with EarlyStopping (patience=3).
- Trained model, tokenizer, and history are saved to `models/`.

Expected training time: **5–15 minutes** on a modern CPU.

---

## Running the Prediction Interface

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

Type a sentence in the input box and the predicted next word appears instantly.

---

## Module Descriptions

| File | Purpose |
|------|---------|
| `data_loader.py` | Downloads the Tiny Shakespeare corpus once and caches it locally. Returns the raw text as a string. |
| `preprocessing.py` | Cleans text (lowercase, remove noise), fits a Keras Tokenizer, generates fixed-length n-gram input sequences, pads them, one-hot encodes labels, and splits into train/val sets. |
| `model.py` | Defines the `Sequential` LSTM model: Embedding → LSTM(128) → Dense(128, ReLU) → Dense(vocab_size, Softmax). Compiles with Adam + categorical cross-entropy. |
| `train.py` | Runs `model.fit()` with `EarlyStopping` and `ModelCheckpoint` callbacks, then saves all artefacts. |
| `predict.py` | Loads saved model and tokenizer, tokenizes and pads a seed sentence, runs inference, and returns the top predicted word. |
| `utils.py` | Helper functions: `set_seed`, `save_tokenizer`, `load_tokenizer`, `save_history`. |

---

## Model Architecture

```
Layer             Output Shape        Notes
──────────────────────────────────────────────────────
Embedding         (None, 10, 100)     vocab_size × 100-dim vectors
LSTM              (None, 128)         128 memory cells
Dense (hidden)    (None, 128)         ReLU activation
Dense (output)    (None, vocab_size)  Softmax → probability distribution
```

- **Loss:** categorical cross-entropy
- **Optimizer:** Adam (default lr = 0.001)
- **Metric:** accuracy

---

## Hyperparameters

These are set at the top of `main.py` and can be changed without touching other files:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEQUENCE_LENGTH` | 10 | Words of context fed to the model |
| `EMBEDDING_DIM` | 100 | Size of each word embedding |
| `LSTM_UNITS` | 128 | LSTM hidden state size |
| `DENSE_UNITS` | 128 | Hidden Dense layer size |
| `MAX_EPOCHS` | 20 | Maximum training epochs |
| `BATCH_SIZE` | 128 | Samples per gradient update |

---

## Example Output

```
Seed:  "to be or not to"
Next word predicted:  "be"

Seed:  "all the world is"
Next word predicted:  "a"
```

---

## Troubleshooting

| Problem | Solution |
|---------|---------|
| `FileNotFoundError: Model not found` | Run `python main.py` first to train and save the model. |
| Download fails | Check your internet connection. You can also manually place the dataset at `data/shakespeare.txt`. |
| `ModuleNotFoundError` | Make sure you activated your virtual environment and ran `pip install -r requirements.txt`. |
| Low accuracy | This is expected for a small model on limited data. Try increasing `MAX_EPOCHS` or `LSTM_UNITS` in `main.py`. |

---

## License

The Tiny Shakespeare dataset is in the **public domain**.  
This project code is released under the **MIT License**.
