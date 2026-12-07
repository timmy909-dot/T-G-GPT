
import json
import torch
import torch.nn as nn

from model import TGGPT083
from tokenizers import Tokenizer

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TOKENIZER_PATH = "tg_gpt_0824_tokenizer.json"
DATA_PATH = "conversations.json"
MODEL_PATH = "tg_gpt_083.pth"

tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

vocab_size = tokenizer.get_vocab_size()
eos_id = tokenizer.token_to_id("[EOS]")

if eos_id is None:
    raise ValueError("[EOS] 토큰이 없습니다.")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    conversations = json.load(f)

model = TGGPT083(vocab_size).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0001
)

loss_fn = nn.CrossEntropyLoss(
    ignore_index=-100
)

model.train()

for epoch in range(100):
    total_loss = 0
    count = 0

    for item in conversations:
        prefix = (
            "사용자: " + item["question"]
            + "\nT&G GPT:"
        )

        full_text = (
            prefix + " " + item["answer"]
        )

        prefix_ids = tokenizer.encode(prefix).ids
        full_ids = tokenizer.encode(full_text).ids
        full_ids.append(eos_id)

        if len(full_ids) < 2:
            continue

        if len(full_ids) > 128:
            continue

        x = torch.tensor(
            [full_ids[:-1]],
            dtype=torch.long,
            device=device
        )

        y = torch.tensor(
            [full_ids[1:]],
            dtype=torch.long,
            device=device
        )

        # 질문 부분은 학습 대상에서 제외
        mask_length = max(0, len(prefix_ids) - 1)
        y[:, :mask_length] = -100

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
        count += 1

    average_loss = (
        total_loss / count if count else 0
    )

    print(
        f"Epoch {epoch + 1}/100 "
        f"Loss: {average_loss:.4f}"
    )

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("T&G GPT 0.843 학습 완료!")
