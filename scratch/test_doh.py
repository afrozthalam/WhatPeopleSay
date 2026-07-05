import requests

def test_google_dns(hostname: str):
    url = f"https://dns.google/resolve?name={hostname}"
    try:
        resp = requests.get(url, timeout=5)
        print("Google DNS Status:", resp.status_code)
        if resp.status_code == 200:
            print("Google DNS Response:", resp.json())
    except Exception as e:
        print("Google DNS Error:", e)

test_google_dns("api-inference.huggingface.co")
test_google_dns("huggingface.co")
