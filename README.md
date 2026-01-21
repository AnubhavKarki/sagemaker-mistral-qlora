# Fine-Tuning Mistral 7B with QLoRA on AWS SageMaker

A complete end-to-end project for fine-tuning Mistral 7B using QLoRA on AWS SageMaker, deploying as a serverless endpoint, and building an interactive Streamlit UI.

## Description

This project demonstrates efficient fine-tuning of the Mistral 7B model using QLoRA on AWS SageMaker. It processes the Databricks Dolly 15k dataset, trains a parameter-efficient model, deploys it as a SageMaker endpoint, and provides serverless inference via Lambda with a Streamlit frontend.

## Key Concepts

**QLoRA (Quantized Low-Rank Adaptation)** enables efficient fine-tuning of large language models by combining 4-bit quantization with LoRA adapters. Instead of updating all 7B+ parameters, only small rank-decomposition matrices (~1% of parameters) are trained while keeping the base model quantized.

**Quantization** reduces model precision from 16-bit floats to 4-bit integers (NF4), shrinking memory usage from ~28GB to ~7GB for Mistral 7B while maintaining most performance.

**bfloat16** provides the dynamic range of float32 with half the memory of float16, ideal for gradient computations on modern GPUs.

## Features

- QLoRA fine-tuning of Mistral 7B on AWS SageMaker (ml.g5.24xlarge)
- Automated dataset preprocessing and S3 integration
- Serverless inference via SageMaker endpoints and Lambda
- Interactive Streamlit UI for model interaction
- Production-ready deployment pipeline

## Architecture / Workflow

```
Dolly 15k Dataset → Preprocessing → S3 → SageMaker Training (QLoRA)
                                              ↓
                                    SageMaker Endpoint → Lambda → Streamlit UI
```

1. **Data Prep**: Load, tokenize, chunk Dolly dataset → S3
2. **Training**: QLoRA fine-tuning on ml.g5.4xlarge → Model artifacts
3. **Deployment**: HuggingFace DLC → Real-time SageMaker endpoint
4. **Inference**: Direct endpoint queries + Lambda + Streamlit UI

## Prerequisites / Requirements

- AWS account with SageMaker, S3, Lambda, IAM permissions
- AWS CLI configured (`aws configure`)
- Python 3.8+ with required libraries
- SageMaker notebook instance or local environment with boto3
- GPU instances: ml.g5.4xlarge (training), ml.g5.xlarge (inference)

Key techniques from `run_clm.py`:

```python
# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",      # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA config (r=64 targets q_proj, k_proj, v_proj)
peft_config = LoraConfig(
    r=64, lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj"]
)
```

## Setup Instructions

### 1. Dataset Preparation

Process Dolly 15k dataset and upload to S3:

```python
from datasets import load_dataset
from transformers import AutoTokenizer

dataset = load_dataset("databricks/databricks-dolly-15k", split="train")
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
# Tokenize, chunk, save to S3
```

Run `LLMNotebook.py` to prepare training data.

### 2. Model Training

Launch SageMaker training job:

```python
from sagemaker.train import ModelTrainer

trainer = ModelTrainer(
    training_image=training_image,
    source_code=SourceCode(source_dir="scripts", entry_script="run_clm.py"),
    compute=Compute(instance_type="ml.g5.4xlarge", instance_count=1),
    role=role,
)
trainer.train(input_data_config=[InputData(channel_name="training", data_source=f"s3://{bucket}/processed/mixtral/dolly/train")])
```

Execute `TrainingJob.py`.

### 3. Model Deployment

Deploy fine-tuned model as SageMaker endpoint:

```python
from sagemaker.huggingface import HuggingFaceModel

huggingface_model = HuggingFaceModel(image_uri=image_uri, env=hub, role=role)
predictor = huggingface_model.deploy(initial_instance_count=1, instance_type="ml.g5.xlarge")
```

Run `deployModel.py`.

### 4. Inference

Query the deployed endpoint:

```python
import boto3, json

sm_runtime = boto3.client("sagemaker-runtime", region_name="ap-southeast-2")
payload = {"inputs": "Explain transformers like I'm 12."}
response = sm_runtime.invoke_endpoint(EndpointName=endpoint_name, ContentType="application/json", Body=json.dumps(payload))
```

### 5. Streamlit App

Launch interactive UI:

```bash
streamlit run streamlit_app.py
```

## Usage Examples

### Direct Endpoint Inference

```python
# endpointInference.py
payload = {"inputs": "What is machine learning?"}
response = sm_runtime.invoke_endpoint(EndpointName=endpoint_name, Body=json.dumps(payload))
```

### Serverless Lambda Inference

```python
# LambdaFunction.py
def lambda_handler(event, context):
    payload = {"inputs": event["prompt"]}
    response = sagemaker_runtime.invoke_endpoint(EndpointName=endpoint_name, Body=json.dumps(payload))
    return {"statusCode": 200, "body": response["Body"].read()}
```

## Project Structure

```
├── LLMNotebook.py          # Dataset loading, tokenization, S3 upload
├── TrainingJob.py          # SageMaker QLoRA training job
├── deployModel.py          # Model deployment to SageMaker endpoint
├── endpointInference.py    # Direct endpoint inference
├── LambdaFunction.py       # Serverless Lambda inference
├── streamlit_app.py        # Interactive Streamlit UI
├── scripts/
│   └── run_clm.py          # Training script (HuggingFace DLC)
└── demo/
    └── Streamlit_App_test.png
```

## Demo

![Streamlit App Demo](/demo/Streamlit_App_test.png)

## References

- [AWS SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Databricks Dolly 15k Dataset](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
- [Mistral 7B Model](https://huggingface.co/mistralai/Mistral-7B-v0.1)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)

## Relevant docs:
- [SageMaker Training](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo.html)
- [HuggingFace on SageMaker](https://huggingface.co/docs/sagemaker/index)
- [QLoRA Paper](resources/QLora.pdf)
- [Floats vs bfloat16](resources/Floats_and_Bfloats.pdf)

## License

MIT License - Copyright © 2026 [Anubhav Karki](https://github.com/AnubhavKarki/)