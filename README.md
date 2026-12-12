# LLM hoạt động như thế nào?

Code lab đi kèm khoá học [LLM hoạt động như thế nào?](https://nguyenly.dev/khoa-hoc/llm-hoat-dong-nhu-the-nao) trên nguyenly.dev.

Mọi con số trong bài và trong các demo (xác suất từng token, cách một câu bị tách thành token) đều lấy từ các script này, chạy với một model thật trên máy tính.

## Cài đặt

Cần Python 3 và [uv](https://docs.astral.sh/uv/). Chạy được trên CPU, không cần GPU.

```bash
git clone https://github.com/mt26691/llm-hoat-dong-nhu-the-nao.git
cd llm-hoat-dong-nhu-the-nao
uv venv lab-venv && uv pip install --python lab-venv/bin/python torch transformers tiktoken==0.9.0
```

## Các script

| Script | Làm gì | Bài dùng |
|---|---|---|
| [`tokenizer.py`](tokenizer.py) | Tách các câu mẫu thành token bằng hai bộ `o200k_base` và `cl100k_base` | Token trong AI là gì? |
| [`next_token.py`](next_token.py) | Cho model Qwen2.5-1.5B-Instruct viết tiếp từng token, in xác suất các ứng viên và kết quả lấy mẫu ở từng temperature | LLM là gì?, LLM tạo câu trả lời từng token như thế nào?, Vì sao hỏi cùng một câu lại nhận câu trả lời khác nhau?, LLM học dự đoán token tiếp theo như thế nào?, Vì sao LLM trả lời sai mà nghe vẫn hợp lý?, RAG giúp LLM trả lời dựa trên tài liệu như thế nào? |
| [`export_o200k.py`](export_o200k.py) | Xuất bảng token `o200k_base` cho demo tách token trên trang | Token trong AI là gì? |

```bash
lab-venv/bin/python tokenizer.py > results/tokenizer.json
lab-venv/bin/python next_token.py > results/next_token.json
```

Lần đầu, `next_token.py` tải model từ Hugging Face (khoảng 3 GB). Kết quả dùng trong khoá nằm sẵn ở [`results/`](results/).
