#!/usr/bin/env python3
"""IQ3_S의 표 전체, 부호, 홀수 척도와 실제 텐서의 양 끝을 대조한다."""

import hashlib
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "계약"))
import gguf읽기 as G
import 정수계약 as C


def 검사(raw):
    N, S, B = raw.shape
    assert G.블록[G.IQ3_S] == (256, B)
    K = S * 256
    형식, q, a, b = w = C.풀기K(G.IQ3_S, raw, N, K)
    assert 형식 == "IQ3_S" and b is None
    원본 = np.empty((N, K), np.float32)
    for n in range(N):
        for s in range(S):
            블록 = raw[n, s].tobytes()
            d, = struct.unpack_from("<e", 블록)
            for j in range(8):
                척 = 1 + 2 * ((블록[106 + j // 2] >> (4 * (j % 2))) & 15)
                assert a[n, 8 * s + j] == d * 척
                for k in range(32):
                    번호 = 블록[2 + 8 * j + k // 4] + 256 * ((블록[66 + j] >> (k // 4)) & 1)
                    부호 = -1 if 블록[74 + 4 * j + k // 8] & (1 << (k % 8)) else 1
                    정수 = 부호 * int(C._IQ3S표[번호, k % 4])
                    i = s * 256 + j * 32 + k
                    assert q[n, i] == 정수
                    원본[n, i] = d * 척 * 정수
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 원본)
    위치 = np.arange(0, K, 32) + np.arange(K // 32) % 32
    x = np.eye(K, dtype=np.float32)[위치]
    for 자리 in (1, 2):
        for 곱 in (C.행렬곱K, C.행렬곱K블라스):
            np.testing.assert_array_equal(곱(x, w, np.zeros(N, np.float32), 자리수=자리), 원본[:, 위치].T)
    print(f"통과  IQ3_S 정수 {q.size}개 · 척도 {a.size}개 · 단위 입력 {len(x)}행")


if __name__ == "__main__":
    # llama.cpp b12662 iq3s_grid의 원본 리틀 엔디언 바이트와 일치해야 한다.
    assert hashlib.sha256(C._IQ3S표.tobytes()).hexdigest() == "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f"
    호스트 = (Path(__file__).resolve().parents[1] / "엔진/가중치K.gl").read_text("utf-8")
    assert f'반환 "{C._IQ3S번호.decode()}".' in 호스트
    raw = np.random.default_rng(21).integers(0, 256, (4, 2, 110), dtype=np.uint8)
    raw[:, :, :2] = np.array([1, 0.125], dtype="<f2").view(np.uint8).reshape(2, 2)
    raw[:, :, 2:66] = np.arange(512).reshape(4, 2, 64) % 256
    raw[:2, :, 66:74] = 0
    raw[2:, :, 66:74] = 255
    검사(raw)
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        자료 = [g.원(n)[2].reshape(-1, 110)[[0, -1]] for n, (t, _, _) in g.tensors.items() if t == G.IQ3_S]
        검사(np.stack(자료))
