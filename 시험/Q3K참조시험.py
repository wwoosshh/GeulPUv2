#!/usr/bin/env python3
"""Q3_K 원본의 각 비트를 따로 읽어 CPU 참조의 정수와 척도, 임베딩을 대조한다."""

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "계약"))
import gguf읽기 as G
import 정수계약 as C


def 검사(raw):
    N, S, B = raw.shape
    assert (256, B) == G.블록[G.Q3_K]
    형식, q, a, b = w = C.풀기K(G.Q3_K, raw, N, S * 256)
    assert 형식 == "Q3_K" and b is None
    정수 = np.empty_like(q)
    척 = np.empty_like(a)
    for n in range(N):
        for s in range(S):
            블록 = raw[n, s].tobytes()
            d = struct.unpack_from("<e", 블록, 108)[0]
            부호 = int.from_bytes(블록[:32], "little")
            아래 = int.from_bytes(블록[96:104], "little")
            위 = int.from_bytes(블록[104:108], "little")
            for j in range(16):
                v = ((아래 >> (8 * (j % 8) + 4 * (j // 8))) & 15) + 16 * ((위 >> (8 * (j % 4) + 2 * (j // 4))) & 3)
                척[n, 16 * s + j] = d * (v - 32)
            for i in range(256):
                r, k = divmod(i, 32)
                u = (블록[32 + (r // 4) * 32 + k] >> (2 * (r % 4))) & 3
                정수[n, 256 * s + i] = u if (부호 >> (8 * k + r)) & 1 else u - 4
    np.testing.assert_array_equal(q, 정수)
    np.testing.assert_array_equal(a.view("<u4"), 척.view("<u4"))
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 정수 * 척.repeat(16, axis=1))
    print(f"통과  Q3_K 정수 {q.size}개 · 척도 {a.size}개")


if __name__ == "__main__":
    raw = np.random.default_rng(11).integers(0, 256, (8, 4, 110), dtype=np.uint8)
    raw[0] = 0
    raw[1] = 255
    raw[:, :, -2:] = np.array([1, -2, 0.125, 2**-20], dtype="<f2").view(np.uint8).reshape(4, 2)
    검사(raw)
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        자료 = []
        for n, (t, _, _) in g.tensors.items():
            if t == G.Q3_K:
                자료.append(g.원(n)[2].reshape(-1, 110)[[0, -1]])
        검사(np.stack(자료))
