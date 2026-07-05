import requests
import json
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
token = "hf_YourFreeTokenHere" # We'll check if they put a token in .env

# Load token from .env
try:
    with open(".env", "r") as f:
        for line in f:
            if line.startswith("HF_API_KEY="):
                token = line.split("=", 1)[1].strip()
except Exception as e:
    print("Could not read .env:", e)

headers = {"Authorization": f"Bearer {token}"} if token and "YourFreeToken" not in token else {}
payload = {"inputs": ["lonely"], "options": {"wait_for_model": True}}

urls = [
    f"https://api-inference.huggingface.co/pipeline/feature-extraction/{MODEL_NAME}",
    f"https://api-inference.huggingface.co/models/{MODEL_NAME}"
]

for url in urls:
    print(f"\nQuerying: {url}")
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        print("Status Code:", resp.status_code)
        if resp.status_code == 200:
            data = resp.json()
            arr = np.array(data)
            print("Response Type:", type(data))
            print("Numpy Array Shape:", arr.shape)
            print("First 5 elements:", arr.flatten()[:5])
        else:
            print("Response Text:", resp.text)
    except Exception as e:
        print("Error:", e)
