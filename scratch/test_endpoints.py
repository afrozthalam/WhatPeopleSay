import requests
import os
from dotenv import load_dotenv

load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

def test_endpoint(url: str, payload: dict):
    print(f"\nTesting: {url}")
    headers = {}
    if HF_API_KEY:
        headers["Authorization"] = f"Bearer {HF_API_KEY}"
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        print("Status:", resp.status_code)
        if resp.status_code == 200:
            res = resp.json()
            if isinstance(res, list) and len(res) > 0:
                print("Success! Result preview:", res[0][:5] if isinstance(res[0], list) else res[:5])
            else:
                print("Success! Result:", str(res)[:100])
        else:
            print("Response:", resp.text)
    except Exception as e:
        print("Error:", e)

model_id = "sentence-transformers/all-MiniLM-L6-v2"
# Test the original api-inference domain, but with inputs passed as standard dictionary wrapper
test_endpoint(f"https://api-inference.huggingface.co/models/{model_id}", {"inputs": "lonely"})
test_endpoint(f"https://api-inference.huggingface.co/models/{model_id}", {"inputs": ["lonely"]})
