import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.model import load_model, generate_text


MODEL_PATH = "models/pride_prejudice_lstm_model.pt"

app = FastAPI(
    title="LSTM Language Model API",
    description="REST API for text generation using a trained LSTM model.",
    version="1.0.0"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
word2idx = None
idx2word = None
seq_length = None
load_error = None

try:
    model, word2idx, idx2word, seq_length = load_model(MODEL_PATH, device)
except Exception as e:
    load_error = str(e)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, example="she was persuaded that")
    max_length: int = Field(50, ge=1, le=300)
    temperature: float = Field(0.5, gt=0, le=2.0)
    top_k: int = Field(10, ge=1, le=100)


class GenerateResponse(BaseModel):
    prompt: str
    generated_text: str


@app.get("/")
def root():
    return {"message": "LSTM Language Model API is running"}


@app.get("/health")
def health():
    if model is None:
        return {"status": "error", "message": load_error}

    return {"status": "ok", "device": str(device)}


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=500, detail=f"Model is not loaded: {load_error}")

    try:
        text = generate_text(
            model=model,
            start_text=request.prompt,
            word2idx=word2idx,
            idx2word=idx2word,
            seq_length=seq_length,
            device=device,
            max_length=request.max_length,
            temperature=request.temperature,
            top_k=request.top_k
        )

        return GenerateResponse(
            prompt=request.prompt,
            generated_text=text
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")