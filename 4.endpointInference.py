import boto3
import json

endpoint_name = "huggingface-pytorch-tgi-inference-2026-01-11-01-46-21-366"
region = "ap-southeast-2"

sm_runtime = boto3.client("sagemaker-runtime", region_name=region)

payload = {
    "inputs": "Explain transformers like I'm 12.",
    "parameters": {
        "max_new_tokens": 200,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50
    }
}

response = sm_runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType="application/json",
    Body=json.dumps(payload),
)

result = json.loads(response["Body"].read())
print(result[0]["generated_text"])
