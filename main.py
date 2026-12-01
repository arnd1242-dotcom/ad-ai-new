
import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="AD AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "AD AI is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/chat")
async def chat(data: ChatRequest):
    api_key = os.getenv("AI_API_KEY")

    if not api_key:
        raise HTTPException(500, "AI API key is not configured")

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are AD AI, a helpful and intelligent "
                                "personal assistant. Reply naturally in "
                                "the language used by the user. "
                                "Be clear, friendly and accurate."
                            )
                        },
                        {"role": "user", "content": data.message}
                    ],
                    "temperature": 0.7
                }
            )

            response.raise_for_status()
            result = response.json()
            return {"reply": result["choices"][0]["message"]["content"]}

    except httpx.HTTPStatusError as e:
        raise HTTPException(502, "AI provider error")
    except Exception:
        raise HTTPException(500, "AD AI server error")
