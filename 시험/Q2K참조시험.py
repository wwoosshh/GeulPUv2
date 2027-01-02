#!/usr/bin/env python3
"""Q2_K의 값·척도·최솟값과 16칸별 누산을 별도 계산과 대조한다."""

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "계약"))
import gguf읽기 as G
import 정수계약 as C


def 검사(raw):
    N, S, B = raw.shape
    assert G.블록[G.Q2_K] == (256, B)
    K = S * 256
    형식, q, a, b = w = C.풀기K(G.Q2_K, raw, N, K)
    assert 형식 == "Q2_K"
    원본 = np.empty((N, K), np.float32)
    for n in range(N):
        for s in range(S):
            블록 = raw[n, s].tobytes()
            d, m = struct.unpack_from("<ee", 블록, 80)
            for j in range(16):
                최소, 척 = divmod(블록[j], 16)
                assert a[n, 16 * s + j] == d * 척 and b[n, 16 * s + j] == m * 최소
                for k in range(16):
                    i = s * 256 + 16 * j + k
                    바이트 = 블록[16 + 32 * (j // 8) + 16 * (j % 2) + k]
                    정수 = (바이트 >> (2 * ((j // 2) % 4))) & 3
                    assert q[n, i] == 정수
                    원본[n, i] = d * 척 * 정수 - m * 최소
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 원본)
    # 한 행에 단위 입력 하나만 둔다. 앞뒤 16칸의 최솟값이 섞이면 원본의 해당 칸과 달라진다.
    위치 = np.arange(0, K, 16) + np.arange(K // 16) % 16
    x = np.eye(K, dtype=np.float32)[위치]
    영 = np.zeros(N, np.float32)
    for 자리 in (1, 2):
        for 곱 in (C.행렬곱K, C.행렬곱K블라스):
            np.testing.assert_array_equal(곱(x, w, 영, 자리수=자리), 원본[:, 위치].T)
    print(f"통과  Q2_K 정수 {q.size}개 · 척도와 최솟값 {a.size}쌍 · 단위 입력 {len(x)}행")


if __name__ == "__main__":
    raw = np.random.default_rng(10).integers(0, 256, (7, 2, 84), dtype=np.uint8)
    raw[0] = 0
    raw[1] = 255
    raw[:, :, 80:] = np.array([1, 2, 0.0625, 0.125], dtype="<f2").view(np.uint8).reshape(2, 4)
    검사(raw)
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        자료 = [g.원(n)[2].reshape(-1, 84)[[0, -1]] for n, (t, _, _) in g.tensors.items() if t == G.Q2_K]
        검사(np.stack(자료))
