import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer
import torch

# Load tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# Load dataset
data = pd.read_csv("dataset/train.csv")

# Features and labels
texts = data["comment"].tolist()
labels = data["toxic"].tolist()

# Split data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42
)

# Tokenize
train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=128
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=128
)

print("=" * 50)
print("Dataset Loaded Successfully")
print("=" * 50)

print("Training Samples :", len(train_texts))
print("Testing Samples  :", len(test_texts))