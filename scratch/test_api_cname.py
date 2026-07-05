import requests

def test_google_dns(hostname: str):
    url = f"https://dns.google/resolve?name={hostname}&type=A"
    try:
        resp = requests.get(url, timeout=5)
        print(f"Google DNS Status for {hostname}:", resp.status_code)
        if resp.status_code == 200:
            print("Response Answers:", resp.json().get("Answer", []))
    except Exception as e:
        print("Google DNS Error:", e)

test_google_dns("router.huggingface.co")
test_google_dns("api-inference.huggingface.co")
