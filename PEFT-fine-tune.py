# =========================
# 1. Imports
# =========================
import pandas as pd
from sklearn.model_selection import train_test_split

from datasets import Dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

# =========================
# 2. Load CSV Dataset
# =========================
DATA_PATH = "data/PEFT.csv"

data = pd.read_csv(DATA_PATH)

print("Total samples:", len(data))
print(data.head())

# =========================
# 3. Train / Validation / Test Split
# =========================
train_df, temp_df = train_test_split(
    data,
    test_size=0.3,
    random_state=42,
    stratify=data["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["label"]
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

# =========================
# 4. Convert Pandas → HF Dataset
# =========================
train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

# =========================
# 5. Tokenizer
# =========================
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

def tokenize_fn(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_dataset = train_dataset.map(tokenize_fn, batched=True)
val_dataset = val_dataset.map(tokenize_fn, batched=True)
test_dataset = test_dataset.map(tokenize_fn, batched=True)

# Remove text column
train_dataset = train_dataset.remove_columns(["text"])
val_dataset = val_dataset.remove_columns(["text"])
test_dataset = test_dataset.remove_columns(["text"])

# Set format for PyTorch
train_dataset.set_format("torch")
val_dataset.set_format("torch")
test_dataset.set_format("torch")

# =========================
# 6. Load BERT Model
# =========================
num_labels = data["label"].nunique()

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=num_labels
)

# =========================
# 7. Training Arguments
# =========================
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100
)

# =========================
# 8. Trainer
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer
)

# =========================
# 9. Train Model
# =========================
trainer.train()

# =========================
# 10. Evaluate on Test Set
# =========================
test_results = trainer.evaluate(test_dataset)
print("Test Results:", test_results)

# =========================
# 11. Save Model & Tokenizer
# =========================
trainer.save_model("./saved_model")
tokenizer.save_pretrained("./saved_model")

print("✅ Training complete and model saved.")
