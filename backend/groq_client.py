# backend/groq_client.py

import os
import requests

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

if not GROQ_API_KEY:
    print("\n[FATAL] GROQ_API_KEY missing. Add it to compose.env or .env\n")
    raise SystemExit(1)


def groq_chat(messages, temperature=0.7, max_tokens=500):
    """Call Groq Chat Completions API and return raw JSON."""
    try:
        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        resp = requests.post(
            GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json=payload,
            timeout=40
        )

        return resp.json()

    except Exception as e:
        return {
            "choices": [{
                "message": {
                    "content": f"[Groq Error] {str(e)}"
                }
            }]
        }


def extract_text(response_json):
    """Return choices[0].message.content or fallback."""
    try:
        return response_json["choices"][0]["message"]["content"]
    except:
        return "[Invalid Groq Response]"
