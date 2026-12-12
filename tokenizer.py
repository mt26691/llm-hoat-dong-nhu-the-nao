#!/usr/bin/env python3
"""Lab chương 3: tách các câu mẫu bằng tiktoken (ghim 0.9.0), hai bộ o200k_base (GPT-4o) và
cl100k_base (GPT-4). In JSON: mỗi câu, mỗi bộ, danh sách token (mảnh chữ, ID, mảnh byte chưa trọn
được đánh dấu partial).

    lab-venv/bin/python tokenizer.py > results/tokenizer.json
"""
import json
import sys

import tiktoken

SENTENCES = [
    'Câu "Ăn ốc nói mò" nghĩa là gì?',
    "Ăn ốc nói mò",
    "An oc noi mo nghia la gi?",
    "Chuồn chuồn bay thấp thì mưa. Hôm nay Đà Nẵng có mưa không?",
    "What does this proverb mean?",
    "Gần mực thì đen, gần đèn thì sáng.",
    "Nước chảy đá mòn. Ăn cháo đá bát.",
    "Uống nước nhớ nguồn",
    "con mèo đuổi con chuột",
    "con chuột đuổi con mèo",
]


def pieces(enc, text):
    out = []
    for i in enc.encode(text):
        b = enc.decode_single_token_bytes(i)
        try:
            s, partial = b.decode("utf-8"), False
        except UnicodeDecodeError:
            s, partial = b.decode("utf-8", "replace"), True
        out.append({"id": i, "text": s, "bytes": b.hex(), "partial": partial})
    return out


result = {"tiktoken": tiktoken.__version__, "sentences": []}
for text in SENTENCES:
    row = {"text": text, "chars": len(text)}
    for name in ("o200k_base", "cl100k_base"):
        enc = tiktoken.get_encoding(name)
        toks = pieces(enc, text)
        row[name] = {"count": len(toks), "n_vocab": enc.n_vocab, "tokens": toks}
    result["sentences"].append(row)
json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
