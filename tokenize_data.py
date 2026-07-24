from transformers import DistilBertTokenizer
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/train.csv")

# Load DistilBERT tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# Select the first comment
sample_text = data["comment"][0]

print("=" * 50)
print("Original Comment")
print("=" * 50)
print(sample_text)

print("\n" + "=" * 50)
print("Tokenized Output")
print("=" * 50)

tokens = tokenizer(
    sample_text,
    padding="max_length",
    truncation=True,
    max_length=32,
    return_tensors="pt"
)

print(tokens)