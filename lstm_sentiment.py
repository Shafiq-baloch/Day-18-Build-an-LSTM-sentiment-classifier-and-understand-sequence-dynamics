"""
===========================================================
Day 18 AI Internship
Build an LSTM Sentiment Classifier
Dataset: IMDB Movie Reviews (50,000)
===========================================================
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

print("="*60)
print("TensorFlow Version:", tf.__version__)
print("="*60)


# ==========================================================
# Load IMDB Dataset
# ==========================================================

VOCAB_SIZE = 20000
MAX_LENGTH = 250
BATCH_SIZE = 64
EMBEDDING_DIM = 128

print("\nLoading IMDB Dataset...\n")

(train_text, train_labels), (test_text, test_labels) = tf.keras.datasets.imdb.load_data(
    num_words=VOCAB_SIZE
)

word_index = tf.keras.datasets.imdb.get_word_index()

reverse_word_index = {
    value + 3: key
    for key, value in word_index.items()
}

reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNK>"
reverse_word_index[3] = "<UNUSED>"


def decode_review(encoded_review):
    return " ".join(
        reverse_word_index.get(i, "?")
        for i in encoded_review
    )


train_reviews = [
    decode_review(review)
    for review in train_text
]

test_reviews = [
    decode_review(review)
    for review in test_text
]

print("Training Reviews :", len(train_reviews))
print("Testing Reviews  :", len(test_reviews))

print("\nSample Review:\n")
print(train_reviews[0][:600])

print("\nLabel:", train_labels[0])

# ==========================================================
# Text Vectorization
# ==========================================================

print("\nCreating TextVectorization Layer...\n")

vectorizer = layers.TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_mode="int",
    output_sequence_length=MAX_LENGTH
)

vectorizer.adapt(train_reviews)

print("Vocabulary Size:", len(vectorizer.get_vocabulary()))

# ==========================================================
# TensorFlow Dataset
# ==========================================================

train_ds = tf.data.Dataset.from_tensor_slices(
    (train_reviews, train_labels)
)

test_ds = tf.data.Dataset.from_tensor_slices(
    (test_reviews, test_labels)
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    train_ds
    .shuffle(10000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

test_ds = (
    test_ds
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

print("\nDataset Ready.")
print("="*60)


# ==========================================================
# Build Bidirectional LSTM Model
# ==========================================================

print("\nBuilding Bidirectional LSTM Model...\n")

lstm_model = Sequential([
    vectorizer,

    layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        mask_zero=True
    ),

    layers.Bidirectional(
        layers.LSTM(64)
    ),

    layers.Dropout(0.5),

    layers.Dense(64, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

lstm_model.summary()

print("\nTraining Bidirectional LSTM...\n")

history_lstm = lstm_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=10,
    verbose=1
)

print("\nEvaluating LSTM Model...\n")

lstm_loss, lstm_acc = lstm_model.evaluate(test_ds)

print("=" * 60)
print(f"LSTM Test Accuracy : {lstm_acc:.4f}")
print(f"LSTM Test Loss     : {lstm_loss:.4f}")
print("=" * 60)

lstm_model.save("imdb_lstm.keras")

print("\nLSTM Model Saved Successfully.\n")

# ==========================================================
# Build GRU Model
# ==========================================================

print("\nBuilding GRU Model...\n")

gru_model = Sequential([
    vectorizer,

    layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBEDDING_DIM,
        mask_zero=True
    ),

    layers.Bidirectional(
        layers.GRU(64)
    ),

    layers.Dropout(0.5),

    layers.Dense(64, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(1, activation="sigmoid")
])

gru_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

gru_model.summary()

print("\nTraining GRU Model...\n")

history_gru = gru_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=10,
    verbose=1
)

print("\nEvaluating GRU Model...\n")

gru_loss, gru_acc = gru_model.evaluate(test_ds)

print("=" * 60)
print(f"GRU Test Accuracy : {gru_acc:.4f}")
print(f"GRU Test Loss     : {gru_loss:.4f}")
print("=" * 60)

gru_model.save("imdb_gru.keras")

print("\nGRU Model Saved Successfully.")

# ==========================================================
# Plot Training History
# ==========================================================

print("\nGenerating Accuracy/Loss Plots...\n")

plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history_lstm.history["accuracy"], label="LSTM Train")
plt.plot(history_lstm.history["val_accuracy"], label="LSTM Validation")
plt.plot(history_gru.history["accuracy"], label="GRU Train")
plt.plot(history_gru.history["val_accuracy"], label="GRU Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

# Loss
plt.subplot(1, 2, 2)
plt.plot(history_lstm.history["loss"], label="LSTM Train")
plt.plot(history_lstm.history["val_loss"], label="LSTM Validation")
plt.plot(history_gru.history["loss"], label="GRU Train")
plt.plot(history_gru.history["val_loss"], label="GRU Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_history.png")
plt.show()

print("Training history plot saved as 'training_history.png'.")

# ==========================================================
# Compare LSTM vs GRU
# ==========================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(f"LSTM Accuracy : {lstm_acc:.4f}")
print(f"GRU Accuracy  : {gru_acc:.4f}")

if lstm_acc > gru_acc:
    print("\nLSTM performed better than GRU.")
elif gru_acc > lstm_acc:
    print("\nGRU performed better than LSTM.")
else:
    print("\nBoth models achieved the same accuracy.")

# ==========================================================
# Print 5 Misclassified Reviews (LSTM)
# ==========================================================

print("\n" + "=" * 60)
print("5 MISCLASSIFIED REVIEWS")
print("=" * 60)

predictions = lstm_model.predict(
    np.array(test_reviews),
    batch_size=128,
    verbose=1
)

predicted_labels = (predictions > 0.5).astype(int).flatten()

misclassified = np.where(predicted_labels != test_labels)[0]

print(f"\nTotal Misclassified Reviews: {len(misclassified)}")

for i, idx in enumerate(misclassified[:5], start=1):

    print("\n" + "=" * 60)
    print(f"Misclassified Review #{i}")
    print("=" * 60)

    print("Actual Label    :", "Positive" if test_labels[idx] == 1 else "Negative")
    print("Predicted Label :", "Positive" if predicted_labels[idx] == 1 else "Negative")
    print("\nReview:\n")
    print(test_reviews[idx][:1200])

# ==========================================================
# Final Summary
# ==========================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"""
Dataset                : IMDB Movie Reviews (50,000)
Vocabulary Size        : {VOCAB_SIZE}
Sequence Length        : {MAX_LENGTH}
Embedding Dimension    : {EMBEDDING_DIM}
Epochs                 : 10

LSTM Accuracy          : {lstm_acc:.4f}
GRU Accuracy           : {gru_acc:.4f}

Files Generated:
---------------
✔ imdb_lstm.keras
✔ imdb_gru.keras
✔ training_history.png

Concepts Covered:
-----------------
✔ TextVectorization
✔ Tokenization
✔ Padding / Truncation
✔ Embedding Layer
✔ Bidirectional LSTM
✔ Bidirectional GRU
✔ Binary Sentiment Classification
✔ Sequence Learning
✔ Backpropagation Through Time (BPTT)
✔ Model Comparison
✔ Misclassification Analysis

Day 18 Completed Successfully!
""")