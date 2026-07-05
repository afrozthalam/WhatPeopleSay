import requests

try:
    print("Testing huggingface.co connection...")
    resp = requests.get("https://huggingface.co", timeout=10)
    print("Status:", resp.status_code)
except Exception as e:
    print("Error connecting to huggingface.co:", e)

try:
    print("\nTesting api-inference.huggingface.co connection...")
    resp = requests.get("https://api-inference.huggingface.co", timeout=10)
    print("Status:", resp.status_code)
except Exception as e:
    print("Error connecting to api-inference.huggingface.co:", e)
