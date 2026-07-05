import os
from dotenv import load_dotenv
import requests
import urllib3.util.connection

# Load environment variables
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

# 1. Patch urllib3 to resolve api-inference.huggingface.co directly to its public IP
orig_create_connection = urllib3.util.connection.create_connection

def patched_create_connection(address, *args, **kwargs):
    host, port = address
    if host == "api-inference.huggingface.co":
        # Point to one of the resolved Cloudfront IPs for huggingface.co
        print(f"[DNS Patch] Resolving {host} -> 13.35.20.37")
        return orig_create_connection(("13.35.20.37", port), *args, **kwargs)
    return orig_create_connection(address, *args, **kwargs)

urllib3.util.connection.create_connection = patched_create_connection

# 2. Query Hugging Face Inference API
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
api_url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{MODEL_NAME}"
headers = {}
if HF_API_KEY:
    headers["Authorization"] = f"Bearer {HF_API_KEY}"

payload = {"inputs": ["lonely"], "options": {"wait_for_model": True}}

try:
    print(f"Sending request to: {api_url}")
    resp = requests.post(api_url, headers=headers, json=payload, timeout=15)
    print("Response Status Code:", resp.status_code)
    if resp.status_code == 200:
        emb = resp.json()
        print("Success! Embedding dimensions:", len(emb[0]))
        print("First 5 dimensions:", emb[0][:5])
    else:
        print("Response Content:", resp.text)
except Exception as e:
    print("Error during request:", e)
