"""
    Paste this code into the Lambda function to use it.
"""

import json
import boto3

sagemaker_runtime = boto3.client('sagemaker-runtime')

def lambda_handler(event, context):
    endpoint_name = "huggingface-pytorch-tgi-inference-2026-01-11-01-46-21-366"
    prompt = "What is deep learning?"
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 200,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50
            }
    }

    try:
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps(payload)
        )
    
        response_body = json.loads(response['Body'].read().decode('utf-8'))

        generated_text = response_body[0]['generated_text']

        return {
            'statusCode': 200,
            'body': json.dumps({'generated_text': generated_text})
        }
    except Exception as e:
        print(f"Error: {e}")

        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }