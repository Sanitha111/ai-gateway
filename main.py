import os, time, sqlite3
import httpx
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
URL = "https://api.groq.com/openai/v1/chat/completions"

# Price per 1M tokens (input, output). CHECK groq.com/pricing and update!
PRICES = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
}

app = FastAPI()

# --- database setup ---
db = sqlite3.connect("gateway.db", check_same_thread=False)
db.execute("""CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT, input_tokens INTEGER, output_tokens INTEGER,
    latency REAL, cost REAL, status TEXT
)""")

class ChatRequest(BaseModel):
    prompt: str
    model: str = "openai/gpt-oss-20b"

def calc_cost(model, in_tok, out_tok):
    in_price, out_price = PRICES[model]
    return (in_tok * in_price + out_tok * out_price) / 1_000_000

@app.post("/v1/chat")
async def chat(req: ChatRequest):
    start = time.time()
    body = {"model": req.model,
            "messages": [{"role": "user", "content": req.prompt}]}
    headers = {"Authorization": f"Bearer {API_KEY}"}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(URL, json=body, headers=headers)
            r.raise_for_status()
        data = r.json()
        answer = data["choices"][0]["message"]["content"]
        in_tok = data["usage"]["prompt_tokens"]
        out_tok = data["usage"]["completion_tokens"]
        status = "success"
    except Exception as e:
        answer, in_tok, out_tok, status = str(e), 0, 0, "error"

    latency = round(time.time() - start, 3)
    cost = calc_cost(req.model, in_tok, out_tok)

    db.execute("INSERT INTO requests (model, input_tokens, output_tokens, latency, cost, status) VALUES (?,?,?,?,?,?)",
               (req.model, in_tok, out_tok, latency, cost, status))
    db.commit()

    return {"answer": answer, "model": req.model, "tokens": in_tok + out_tok,
            "latency": latency, "cost": cost, "status": status}