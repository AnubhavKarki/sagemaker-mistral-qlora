# Setup and Load the Dataset

import sagemaker
import boto3
import os
from datasets import load_dataset
from random import randrange
from transformers import AutoTokenizer
from random import randint
from itertools import chain
from functools import partial
import s3fs

# Use env vars instead of hardcoding
role = os.environ.get("AWS_ROLE_ARN")
bucket = "ak-finetune-bucket" 
region = os.environ.get("AWS_REGION")

# session = sagemaker.Session()    # Requires sagemaker older package version

# # Instead of get_execution_role()
role = os.environ.get("AWS_ROLE_ARN")

# Print the region and role:
# print(role)
# print(session.boto_region_name)

# Load the dataset:
dataset = load_dataset("databricks/databricks-dolly-15k", split="train")

# Shuffle and select 5% of the dataset (to validate the training job):
dataset = dataset.shuffle(seed=42)
dataset = dataset.select(range(int(0.05 * len(dataset))))

# Print the dataset size:
# print(f"Dataset size: {len(dataset)}")
# print(dataset[randrange(len(dataset))])

# Format the dataset for the model:
def format_dolly(sample):
    instruction = f"### Instruction:\n{sample['instruction']}"
    context = f"### Context:\n{sample['context']}" if len(sample['context']) > 0 else None
    response = f"### Response:\n{sample['response']}"
    
    prompt = "\n\n".join([i for i in [instruction, context, response] if i is not None])
    
    return prompt

# print(format_dolly(dataset[randrange(len(dataset))]))

# Load the model and tokenizer:
model_id = "mistralai/Mixtral-8x7B-v0.1"
tokenizer= AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# Template the dataset:
def template_dataset(sample):
    sample['text'] = f"{format_dolly(sample)}{tokenizer.eos_token}"
    return sample

# Tokenize the dataset:
dataset = dataset.map(template_dataset, remove_columns=list(dataset.features))

# Print a random sample from the dataset:
# print(dataset[randint(0,len(dataset)-1)]['text'])

remainder = {'input_ids': [], 'attention_mask': [], 'token_type_ids': []}

def chunk(sample, chunk_length=512):
    global remainder
    
    concatenated_examples = {k: list(chain(*sample[k])) for k in sample.keys()}
    concatenated_examples = {
        k: remainder[k] + concatenated_examples[k] for k in concatenated_examples.keys()
    }
    batch_total_length = len(concatenated_examples[list(sample.keys())[0]])
    
    if batch_total_length >= chunk_length:
        batch_total_length = (batch_total_length // chunk_length) * chunk_length
    
    result = {
        k: [t[i: i + chunk_length] for i in range(0, batch_total_length, chunk_length)] for k, t in concatenated_examples.items()
    }
    
    remainder = {
        k: concatenated_examples[k][batch_total_length:] for k in concatenated_examples.keys()
    }
    result["labels"] = result["input_ids"].copy()
    return result

# Tokenize the dataset:
lm_dataset = dataset.map(
    lambda sample: tokenizer(sample['text']),
    batched=True,
    remove_columns=list(dataset.features)
).map(
    partial(chunk, chunk_length=512),
    batched=True
)

print(f"Toal number of samples: {len(lm_dataset)}")

# Save to s3:
training_input_path = f"s3://{bucket}/processed/mixtral/dolly/train"

# Save locally:
# training_input_path = f"./lm_dataset"

lm_dataset.save_to_disk(training_input_path) 
print(f"Uploading the dataset to {training_input_path}")