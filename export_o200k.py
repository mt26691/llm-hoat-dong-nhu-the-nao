#!/usr/bin/env python3
"""Xuất bảng xếp hạng o200k_base cho LlmTokenizer (chương 3) tự host trên site.

Nguồn: file tiktoken 0.9.0 tải về và để trong cache (`$TMPDIR/data-gym-cache/fb374d4…`, chính là
https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken, sha256 446a9538…).
Mỗi dòng gốc là `base64 rank`. Rank chạy liền 0..N-1 nên chỉ giữ cột base64: dòng thứ i là token
rank i. Script dừng nếu rank không liền hoặc hash không khớp.

    python3 export_o200k.py [đường-dẫn-file-tiktoken] > ../../../site/public/data/llm/o200k_base.txt
"""
import hashlib
import os
import sys
import tempfile

EXPECTED_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
DEFAULT = os.path.join(
    os.environ.get("TMPDIR", tempfile.gettempdir()), "data-gym-cache", "fb374d419588a4632f3f557e76b4b70aebbca790"
)

src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
raw = open(src, "rb").read()
digest = hashlib.sha256(raw).hexdigest()
if digest != EXPECTED_SHA256:
    sys.exit(f"sha256 không khớp: {digest}")

out = []
for expect, line in enumerate(raw.decode("ascii").splitlines()):
    b64, rank = line.split()
    if int(rank) != expect:
        sys.exit(f"rank không liền ở dòng {expect}: {rank}")
    out.append(b64)

sys.stdout.write("\n".join(out) + "\n")
print(f"{len(out)} token, rank 0..{len(out) - 1}", file=sys.stderr)
