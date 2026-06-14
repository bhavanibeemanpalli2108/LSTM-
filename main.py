"""
main.py
-------
Entry point for the full training pipeline.

Run with:
    python main.py

Pipeline steps
--------------
1. Set random seeds for reproducibility
2. Load the Tiny Shakespeare corpus
3. Clean and normalise the text
4. Tokenize the corpus
5. Generate n-gram input sequences and one-hot labels
6. Split into training and validation sets
7. Build the LSTM model
8. Train the model (with EarlyStopping and ModelCheckpoint)
9. Report final metrics

All artefacts (model, tokenizer, history) are saved inside the models/ directory.
"""

import sys

from src.utils import set_seed
from src import data_loader, preprocessing
from src.model import build_model
from src.train import train

# ---------------------------------------------------------------------------
# Configuration — adjust these to experiment without touching other files
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 10      # Number of preceding words used as context
EMBEDDING_DIM = 100       # Size of each word embedding vector
LSTM_UNITS = 128          # Number of LSTM memory cells
DENSE_UNITS = 128         # Units in the hidden Dense layer
MAX_EPOCHS = 20           # Upper bound on training epochs
BATCH_SIZE = 128          # Mini-batch size
DATA_PATH = "data/shakespeare.txt"


def main() -> None:
    """Run the end-to-end training pipeline."""

    print("=" * 60)
    print("  LSTM Next-Word Prediction — Training Pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1 — Reproducibility
    # ------------------------------------------------------------------
    print("\n[Step 1/7] Setting random seeds...")
    set_seed(42)

    # ------------------------------------------------------------------
    # Step 2 — Load data
    # ------------------------------------------------------------------
    print("\n[Step 2/7] Loading dataset...")
    try:
        corpus = data_loader.load(DATA_PATH)
    except RuntimeError as exc:
        print(f"\n[ERROR] Could not load dataset: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 3 — Clean text
    # ------------------------------------------------------------------
    print("\n[Step 3/7] Cleaning text...")
    cleaned = preprocessing.clean(corpus)

    # ------------------------------------------------------------------
    # Step 4 — Tokenize
    # ------------------------------------------------------------------
    print("\n[Step 4/7] Tokenizing corpus...")
    tokenizer, token_list = preprocessing.tokenize(cleaned)
    vocab_size = len(tokenizer.word_index) + 1  # +1 for 0 padding index
    print(f"  Vocabulary size: {vocab_size:,}")

    # ------------------------------------------------------------------
    # Step 5 — Generate sequences
    # ------------------------------------------------------------------
    print(f"\n[Step 5/7] Generating n-gram sequences (length={SEQUENCE_LENGTH})...")
    X, y = preprocessing.generate_sequences(
        token_list,
        sequence_length=SEQUENCE_LENGTH,
        vocab_size=vocab_size,
    )

    # ------------------------------------------------------------------
    # Step 6 — Train / val split
    # ------------------------------------------------------------------
    print("\n[Step 6/7] Splitting into training and validation sets...")
    X_train, X_val, y_train, y_val = preprocessing.split(X, y)

    # ------------------------------------------------------------------
    # Step 7 — Build model
    # ------------------------------------------------------------------
    print("\n[Step 7/7] Building LSTM model...")
    model = build_model(
        vocab_size=vocab_size,
        sequence_length=SEQUENCE_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
        dense_units=DENSE_UNITS,
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print("\n[Training] Starting model training...")
    history = train(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        tokenizer=tokenizer,
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    final_epoch = len(history["loss"])
    final_train_loss = history["loss"][-1]
    final_val_loss = history["val_loss"][-1]
    final_train_acc = history.get("accuracy", [None])[-1]
    final_val_acc = history.get("val_accuracy", [None])[-1]

    print("\n" + "=" * 60)
    print("  Training Complete")
    print("=" * 60)
    print(f"  Epochs run          : {final_epoch}")
    print(f"  Final train loss    : {final_train_loss:.4f}")
    print(f"  Final val loss      : {final_val_loss:.4f}")
    if final_train_acc is not None:
        print(f"  Final train accuracy: {final_train_acc:.4f}")
    if final_val_acc is not None:
        print(f"  Final val accuracy  : {final_val_acc:.4f}")
    print("\n  Saved artefacts:")
    print("    models/lstm_model.keras")
    print("    models/best_model.keras")
    print("    models/tokenizer.pkl")
    print("    models/training_history.json")
    print("\n  Run 'streamlit run app.py' to start the prediction interface.")
    print("=" * 60)


if __name__ == "__main__":
    main()
