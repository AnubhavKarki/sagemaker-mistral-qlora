import os
import time
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import SourceCode, Compute, InputData

# Load environment variables
role = os.environ.get("AWS_ROLE_ARN")
region = "ap-southeast-2"
bucket = "ak-finetune-bucket"

# Docker image for HuggingFace PyTorch training
training_image = (
    f"763104351884.dkr.ecr.{region}.amazonaws.com/"
    "huggingface-pytorch-training:2.1.0-transformers4.36.0-gpu-py310-cu121-ubuntu20.04"
)

# Hyperparameters for QLoRA fine-tuning
hyperparameters = {
    "model_id": "mistralai/Mixtral-8x7B-v0.1",
    "dataset_path": "/opt/ml/input/data/training",
    "epochs": "1",
    "per_device_train_batch_size": "1",
    "lr": "2e-4",
    "merge_weights": "True",
    # Use environment variable for HuggingFace token
    "hf_token": os.environ.get("HF_TOKEN"),
}

# Initialize SageMaker ModelTrainer
trainer = ModelTrainer(
    training_image=training_image,
    source_code=SourceCode(
        source_dir="scripts",
        entry_script="run_clm.py",
    ),
    compute=Compute(
        instance_type="ml.g5.4xlarge",
        instance_count=1,
    ),
    role=role,
    base_job_name=f"mixtral-qlora-{time.strftime('%Y-%m-%d-%H-%M-%S')}",
    hyperparameters=hyperparameters,
    environment={
        "BUCKET_NAME": bucket,
        "HUGGINGFACE_HUB_CACHE": "/tmp/.cache",
    },
)

# Train the model with input dataset from S3
trainer.train(
    input_data_config=[
        InputData(
            channel_name="training",
            data_source=f"s3://{bucket}/processed/mixtral/dolly/train"
        )
    ]
)
