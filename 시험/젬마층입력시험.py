#!/usr/bin/env python3
"""Gemma 4 층 입력 표의 행 읽기. 선택한 토큰만 독립적으로 풀어 CPU 참조와 비교한다.

python -I -X utf8 시험/젬마층입력시험.py [E2B-BF16.gguf E2B-Q8_0.gguf ...]
"""
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import 참조gemma4 as R
import gguf읽기 as G


이름 = "per_layer_token_embd.weight"


def 검증(g):
    t, (폭, 행수), raw = g.원(이름)
    assert t in (G.F16, G.BF16, G.F32, G.Q8_0)
    # E2B 표에서 239674, 239675는 32비트 부호 있는 인덱스의 경계 양쪽에 있다.
    경계 = (1 << 31) // 폭
    토큰 = [0, min(경계, 행수 - 2), min(경계 + 1, 행수 - 1), 행수 - 1, 1]
    실제 = R.행임베딩K(g, 이름, [토큰[:2], 토큰[2:]])
    assert 실제.shape == (len(토큰), 폭) and 실제.dtype == np.float32
    for i, r in enumerate(토큰):
        if t == G.Q8_0:
            시작 = r * (폭 // 32) * 34
            기대 = []
            for b in range(폭 // 32):
                d, *q = struct.unpack_from("<e32b", raw, 시작 + b * 34)
                기대.extend(d * x for x in q)
        elif t == G.BF16:
            기대 = [struct.unpack("<f", struct.pack("<I", x << 16))[0]
                  for x in struct.unpack_from(f"<{폭}H", raw, r * 폭 * 2)]
        else:
            꼴 = "e" if t == G.F16 else "f"
            기대 = struct.unpack_from(f"<{폭}{꼴}", raw, r * 폭 * struct.calcsize(꼴))
        np.testing.assert_array_equal(실제[i].view("<u4"), np.asarray(기대, "<f4").view("<u4"))
    print(f"통과  {G.이름[t]} {행수}행 중 {토큰} · {실제.size:,}칸")


class 작은표:
    def __init__(self, t):
        self.t = t

    def 원(self, name):
        assert name == 이름
        x = np.arange(-256, 256, dtype=np.float32) / 64
        if self.t == G.Q8_0:
            raw = b"".join(struct.pack("<e32b", (-1)**i / 16, *range(i - 31, i + 1)) for i in range(16))
        elif self.t == G.BF16:
            raw = (x.view("<u4") >> 16).astype("<u2").tobytes()
        else:
            raw = x.astype("<f2" if self.t == G.F16 else "<f4").tobytes()
        return self.t, (64, 8), np.frombuffer(raw, np.uint8)


if __name__ == "__main__":
    for 형식 in (G.F16, G.BF16, G.F32, G.Q8_0):
        검증(작은표(형식))
    for 경로 in sys.argv[1:]:
        검증(G.GGUF(경로))
