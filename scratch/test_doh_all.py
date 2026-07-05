import requests

def test_doh(provider_name: str, url: str):
    print(f"\n--- Testing with {provider_name} DoH ---")
    try:
        resp = requests.get(url, headers={"accept": "application/dns-json"}, timeout=5)
        print("Status:", resp.status_code)
        if resp.status_code == 200:
            print("Response:", resp.json())
    except Exception as e:
        print("Error:", e)

test_doh("Cloudflare", "https://cloudflare-dns.com/dns-query?name=api-inference.huggingface.co&type=A")
test_doh("Google", "https://dns.google/resolve?name=api-inference.huggingface.co&type=A")
test_doh("Quad9", "https://dns.quad9.net:5053/dns-query?name=api-inference.huggingface.co&type=A")
