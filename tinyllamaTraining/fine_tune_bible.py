from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import torch

# Config
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
train_file = "bible_qa_finetune.jsonl"
output_dir = "./tinyjesus-finetuned"

# Load tokenizer and model WITHOUT device_map
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)

# Apply LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],  # adjust to your model architecture
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Move model to device explicitly
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Load dataset
dataset = load_dataset("json", data_files={"train": train_file}, split="train")

# Tokenize function
def tokenize_fn(example):
    prompt = example["prompt"]
    completion = example["completion"]
    full_text = prompt + " " + completion

    tokenized = tokenizer(full_text, truncation=True, max_length=512, padding="max_length")
    prompt_ids = tokenizer(prompt, truncation=True, max_length=512, padding="max_length")["input_ids"]

    labels = [-100] * len(prompt_ids) + tokenized["input_ids"][len(prompt_ids):]
    labels += [-100] * (512 - len(labels))  # pad labels to max length

    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "labels": labels,
    }

tokenized_dataset = dataset.map(tokenize_fn, remove_columns=dataset.column_names)

# Training arguments
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,    # keep batch size low on CPU
    num_train_epochs=1,               # start with 1 epoch to test
    logging_steps=10,
    save_steps=1000,
    save_total_limit=1,
    learning_rate=3e-4,
    fp16=False,                      # disable fp16 since no GPU
    optim="adamw_torch",
    warmup_steps=100,
    report_to="none",
    dataloader_pin_memory=False,     # pin_memory is useless without accelerator, avoid warnings
)



# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer
)

print(f"Using device: {device}")  # should print "cpu"
print(f"Model device: {next(model.parameters()).device}")


# Start training
trainer.train()

# Save the fine-tuned LoRA model
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
