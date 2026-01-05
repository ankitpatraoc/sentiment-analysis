import os
import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from mlflow import log_metric
import pickle

# -----------------------------
# Limit TensorFlow to 1 CPU core
# -----------------------------
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# -----------------------------
# Argument parsing
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--num_epochs", type=int, default=int(os.getenv("EPOCHS", "2")))
parser.add_argument("--data_path", type=str, default="/sentiment-analysis")
args = parser.parse_args()

BATCH_SIZE = args.batch_size
EPOCHS = args.num_epochs
DATA_PATH = args.data_path

FILE_PATH = os.path.join(DATA_PATH, "sentiment_data_file.csv")

print("Training data file:", FILE_PATH)

if not os.path.isfile(FILE_PATH):
    raise FileNotFoundError(f"Training CSV not found: {FILE_PATH}")

MODEL_DIR = "/model/"
MAX_WORDS = 20000
MAX_LEN = 50

print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

# -----------------------------
# Load dataset
# -----------------------------
cols = ["target", "id", "date", "flag", "user", "text"]

df = pd.read_csv(
    FILE_PATH,
    encoding="latin-1",
    header=None,
    names=cols
)

# Convert labels: 0 -> negative, 4 -> positive
df["label"] = df["target"].map({0: 0, 4: 1})

texts = df["text"].values
labels = df["label"].values

# -----------------------------
# Tokenization
# -----------------------------
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
x = pad_sequences(sequences, maxlen=MAX_LEN)

# -----------------------------
# Train-test split
# -----------------------------
x_train, x_test, y_train, y_test = train_test_split(
    x, labels, test_size=0.1, random_state=42
)

# -----------------------------
# Build model
# -----------------------------
model = keras.Sequential([
    layers.Embedding(input_dim=MAX_WORDS, output_dim=128, input_length=MAX_LEN),
    layers.GlobalAveragePooling1D(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# MLflow logging callback
# -----------------------------
class LoggingCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        log_metric("train_loss", logs["loss"], step=epoch)
        log_metric("train_accuracy", logs["accuracy"], step=epoch)
        log_metric("val_loss", logs["val_loss"], step=epoch)
        log_metric("val_accuracy", logs["val_accuracy"], step=epoch)

        # For Katib / stdout parsing
        print(f"accuracy={logs['val_accuracy']}")

# -----------------------------
# Train
# -----------------------------
model.fit(
    x_train,
    y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    callbacks=[
        LoggingCallback(),
        tf.keras.callbacks.TensorBoard(log_dir=MODEL_DIR)
    ],
    verbose=1
)

# -----------------------------
# Evaluate
# -----------------------------
loss, acc = model.evaluate(x_test, y_test)
print("Test accuracy:", acc)

# -----------------------------
# Save model
# -----------------------------
tf.keras.backend.set_learning_phase(0)
tf.saved_model.save(model, MODEL_DIR + "1")


# -----------------------------
# Save tokenizer
# -----------------------------
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.pkl")

with open(TOKENIZER_PATH, "wb") as f:
    pickle.dump(tokenizer, f)

print("Tokenizer saved to:", TOKENIZER_PATH)