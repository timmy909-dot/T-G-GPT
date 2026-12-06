
import json
import torch
import torch.nn as nn
from model import TGGPT083
from tokenizers import Tokenizer

# 실행 장치
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 파일 경로
TOKENIZER_PATH = "tg_gpt_0824_tokenizer.json"
DATA_PATH = "conversations.json"
MODEL_PATH = "tg_gpt_083.pth"

# 토크나이저 불러오기
tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
vocab_size = tokenizer.get_vocab_size()

# 학습 데이터 불러오기
with open(DATA_PATH, "r", encoding="utf-8") as f:
    conversations = json.load(f)

# 대화 데이터를 토큰으로 변환
sequences = []

for item in conversations:
    text = (
        "사용자: " + item["question"]
        + "\nT&G GPT: " + item["answer"]
    )

    ids = tokenizer.encode(text).ids
    sequences.append(ids)

# 모델 생성
model = TGGPT083(vocab_size).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0003
)

loss_fn = nn.CrossEntropyLoss()

# 학습
model.train()

for epoch in range(100):
    total_loss = 0

    for ids in sequences:
        if len(ids) < 2:
            continue

        x = torch.tensor(
            ids[:-1], dtype=torch.long
        ).unsqueeze(0).to(device)

        y = torch.tensor(
            ids[1:], dtype=torch.long
        ).unsqueeze(0).to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = loss_fn(
            logits.reshape(-1, vocab_size),
            y.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/100 "
        f"Loss: {total_loss:.4f}"
    )

# 모델 저장
torch.save(model.state_dict(), MODEL_PATH)

print("T&G GPT 학습 완료!")
