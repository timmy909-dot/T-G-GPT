
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tokenizers import Tokenizer
from model import TGGPT083

app = FastAPI(title="T&G GPT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

tokenizer = Tokenizer.from_file(
    "tg_gpt_0824_tokenizer.json"
)

model = TGGPT083(
    vocab_size=tokenizer.get_vocab_size()
).to(device)

model.load_state_dict(
    torch.load(
        "tg_gpt_083.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {"message": "T&G GPT API is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    prompt = "사용자: " + request.message + "\nT&G GPT:"

    ids = tokenizer.encode(prompt).ids

    if len(ids) > 128:
        ids = ids[-128:]

    x = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    generated = []

    with torch.no_grad():
        for _ in range(80):
            logits = model(x[:, -128:])
            next_logits = logits[:, -1, :]

            next_id = torch.argmax(
                next_logits,
                dim=-1,
                keepdim=True
            )

            token_id = next_id.item()

            if token_id == tokenizer.token_to_id("[EOS]"):
                break

            generated.append(token_id)
            x = torch.cat([x, next_id], dim=1)

    answer = tokenizer.decode(generated)

    return {"answer": answer}
