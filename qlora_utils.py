import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv('data/PEFT.csv')

# Split dataset into training, validation, and test sets
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42)
val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)

print(f"Training set size: {len(train_data)}")
print(f"Validation set size: {len(val_data)}")
print(f"Test set size: {len(test_data)}")

from transformers import GPT2ForSequenceClassification
from qlora_utils import QuantizeModel, LoRALayer

# Load pretrained GPT-2 model
model = GPT2ForSequenceClassification.from_pretrained('gpt2')

# Quantize the model to reduce memory usage
quantized_model = QuantizeModel(model, bits=8)

# Apply LoRA to specific layers (e.g., attention layers)
for name, module in quantized_model.named_modules():
    if 'attention' in name:
        module.apply(LoRALayer)

# Freeze remaining layers
for param in quantized_model.base_model.parameters():
    param.requires_grad = False

    from transformers import Trainer, TrainingArguments

# Set up training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    evaluation_strategy="epoch",
    logging_dir='./logs',
)

# Fine-tune the QLoRA-enhanced model
trainer = Trainer(
    model=quantized_model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
)

# Train the model
trainer.train()