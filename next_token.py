#!/usr/bin/env python3
"""Lab của khoá "LLM hoạt động như thế nào?": lấy số thật cho chương 2, 4, 5, 12, 13, 15.
Ví dụ xuyên suốt: câu "Ăn ốc nói mò" và một sổ tay tục ngữ hai dòng (blueprint §1).

Model: Qwen/Qwen2.5-1.5B-Instruct (mặc định) hoặc 0.5B (biến MODEL), Apache-2.0, snapshot ghim ở REVISIONS.
Chạy trên CPU, float32, torch + transformers bản mới nhất ngày 03/12/2026. Tắt repetition_penalty
(generation_config của Qwen đặt 1.1) để câu greedy khớp bảng từng bước.

    uv venv lab-venv && uv pip install --python lab-venv/bin/python torch transformers tiktoken==0.9.0
    lab-venv/bin/python next_token.py > results/next_token.json

In ra JSON: mỗi tình huống có chuỗi đầu vào (đã qua chat template), vài bước sinh tham lam
(greedy) tới token dừng, mỗi bước top-k ứng viên kèm xác suất và logit (để chương 5 tính lại
phân phối theo temperature trong trình duyệt), và N lần lấy mẫu ở mỗi temperature trong TEMPS.
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import os

# Số dùng trong bài: 1.5B, results/next_token.json. 0.5B để so khi cần (biến MODEL).
REVISIONS = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
}
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
REVISION = REVISIONS[MODEL]
TOPK = 8
STEPS = 60
SAMPLES = 20
TEMPS = [0.7, 1.0]

tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
model.eval()

SO_TAY_DUNG = "- Ăn ốc nói mò: nói không có căn cứ, đoán bừa."
SO_TAY_NHAM = "- Mò kim đáy bể: tìm một thứ rất khó tìm."
QUESTION = 'Câu "Ăn ốc nói mò" nghĩa là gì? Trả lời ngắn.'

CASES = {
    "khong-so-tay": [{"role": "user", "content": QUESTION}],
    "co-so-tay": [{"role": "user", "content": "Sổ tay tục ngữ:\n" + SO_TAY_NHAM + "\n" + SO_TAY_DUNG + "\n\n" + QUESTION}],
    "nham-muc": [{"role": "user", "content": "Sổ tay tục ngữ:\n" + SO_TAY_NHAM + "\n\n" + QUESTION}],
}

MAX_NEW = 60


def piece(i):
    return tok.decode([i])


@torch.no_grad()
def run(messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    out = {"prompt": text, "prompt_tokens": ids.shape[1], "steps": []}
    cur = ids
    for _ in range(STEPS):
        logits = model(cur).logits[0, -1]
        probs = torch.softmax(logits, -1)
        top = torch.topk(probs, TOPK)
        tl = logits[top.indices]
        step = {
            "candidates": [
                {"id": int(i), "piece": piece(int(i)), "p": round(float(p), 4), "logit": round(float(l), 3)}
                for i, p, l in zip(top.indices, top.values, tl)
            ]
        }
        nxt = top.indices[0].view(1, 1)
        step["chosen"] = piece(int(nxt))
        out["steps"].append(step)
        cur = torch.cat([cur, nxt], 1)
        if int(nxt) == tok.eos_token_id or piece(int(nxt)) in ("<|im_end|>",):
            break
    greedy = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0, top_p=None, top_k=None, temperature=None)
    out["greedy"] = tok.decode(greedy[0, ids.shape[1]:], skip_special_tokens=True)
    out["samples"] = {}
    for t in TEMPS:
        samples = []
        for s in range(SAMPLES):
            torch.manual_seed(s)
            g = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=t, top_p=1.0, top_k=0, repetition_penalty=1.0)
            samples.append(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True))
        out["samples"][str(t)] = samples
    return out


@torch.no_grad()
def raw_continuation(text):
    ids = tok(text, return_tensors="pt").input_ids
    logits = model(ids).logits[0, -1]
    probs = torch.softmax(logits, -1)
    top = torch.topk(probs, TOPK)
    return {
        "text": text,
        "tokens": [piece(int(i)) for i in ids[0]],
        "candidates": [{"piece": piece(int(i)), "p": round(float(p), 4)} for i, p in zip(top.indices, top.values)],
    }


result = {"model": MODEL, "revision": REVISION, "cases": {k: run(v) for k, v in CASES.items()}}
result["raw"] = [raw_continuation(t) for t in ["Gần mực thì đen, gần đèn thì", "Gần mực thì đen, gần đèn thì sáng", "Ăn quả nhớ kẻ trồng cây, uống nước nhớ", "Hà Nội là thủ đô của"]]
json.dump(result, sys.stdout, ensure_ascii=False, indent=1)
