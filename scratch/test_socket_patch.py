import socket

# Save the original getaddrinfo
orig_getaddrinfo = socket.getaddrinfo

# Direct resolution cache
HF_IPS_CACHE = {}

def resolve_hf_via_doh(hostname: str) -> str:
    import requests
    target_host = "router.huggingface.co" if hostname == "api-inference.huggingface.co" else hostname
    url = f"https://dns.google/resolve?name={target_host}&type=A"
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            for ans in data.get("Answer", []):
                if ans.get("type") == 1:  # A record
                    return ans.get("data")
    except Exception as e:
        print(f"[DNS Patch Error] DOH lookup failed: {e}")
    return None

def patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host and "huggingface.co" in host:
        if host not in HF_IPS_CACHE:
            resolved_ip = resolve_hf_via_doh(host)
            if resolved_ip:
                print(f"[socket Patch] Direct resolve: {host} -> {resolved_ip}")
                HF_IPS_CACHE[host] = resolved_ip
            else:
                HF_IPS_CACHE[host] = "13.35.20.30"
        return orig_getaddrinfo(HF_IPS_CACHE[host], port, family, type, proto, flags)
    return orig_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = patched_getaddrinfo

import requests
import os
from dotenv import load_dotenv

load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

try:
    print("Testing connection to hf-inference models with sentence similarity payload...")
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    api_url = f"https://router.huggingface.co/hf-inference/models/{MODEL_NAME}"
    headers = {}
    if HF_API_KEY:
        headers["Authorization"] = f"Bearer {HF_API_KEY}"
    
    payload = {
        "inputs": {
            "source_sentence": "lonely",
            "sentences": ["I feel so alone and separated from everyone", "The dog barked at the mailman"]
        }
    }
    resp = requests.post(api_url, headers=headers, json=payload, timeout=15)
    print("Status code:", resp.status_code)
    if resp.status_code == 200:
        res = resp.json()
        print("Success! Sentence Similarity Results:", res)
    else:
        print("Response:", resp.text)
except Exception as e:
    print("Error:", e)
