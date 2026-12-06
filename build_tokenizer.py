
import json
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from tokenizers.normalizers import NFKC
from tokenizers.processors import TemplateProcessing

DATA_PATH = "conversations.json"
OUTPUT_PATH = "tg_gpt_0824_tokenizer.json"

# 대화 데이터 불러오기
with open(DATA_PATH, "r", encoding="utf-8") as f:
    conversations = json.load(f)

# 학습용 문장 모으기
texts = []

for item in conversations:
    texts.append("사용자: " + item["question"])
    texts.append("T&G GPT: " + item["answer"])

# 토크나이저 생성
tokenizer = Tokenizer(
    WordLevel(unk_token="[UNK]")
)

tokenizer.normalizer = NFKC()
tokenizer.pre_tokenizer = Whitespace()

trainer = WordLevelTrainer(
    special_tokens=[
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]"
    ],
    min_frequency=1
)

tokenizer.train_from_iterator(texts, trainer)

# 저장
tokenizer.save(OUTPUT_PATH)

print("토크나이저 생성 완료!")
print("단어 수:", tokenizer.get_vocab_size())
print("저장 파일:", OUTPUT_PATH)
