#!/usr/bin/env python3
"""IQ3_XXS의 격자, 부호와 척도를 원본 배치에서 직접 구해 대조한다."""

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
    assert G.블록[G.IQ3_XXS] == (256, B)
    K = S * 256
    형식, q, a, b = w = C.풀기K(G.IQ3_XXS, raw, N, K)
    assert 형식 == "IQ3_XXS" and b is None and a.dtype == np.float32
    원본 = np.empty((N, K), np.float32)
    for n in range(N):
        for s in range(S):
            블록 = raw[n, s].tobytes()
            d, = struct.unpack_from("<e", 블록)
            for j in range(8):
                정보, = struct.unpack_from("<I", 블록, 66 + 4 * j)
                척 = d * (0.5 + (정보 >> 28)) * 0.5
                assert a[n, 8 * s + j] == 척 * 2
                for k in range(32):
                    번호 = 블록[2 + 8 * j + k // 4]
                    부호 = (정보 >> (7 * (k // 8))) & 127
                    음수 = ((부호 >> (k % 8)) & 1) if k % 8 < 7 else sum((부호 >> t) & 1 for t in range(7)) % 2
                    크기 = (4, 12, 20, 28, 36, 44, 52, 62)[C._IQ3XXS번호[4 * 번호 + k % 4] - 48]
                    정수 = -크기 if 음수 else 크기
                    i = s * 256 + j * 32 + k
                    assert int(q[n, i]) * 2 == 정수
                    원본[n, i] = 척 * 정수
    np.testing.assert_array_equal(C.임베딩K(w, np.arange(N)), 원본)
    위치 = np.arange(0, K, 32) + np.arange(K // 32) % 32
    x = np.eye(K, dtype=np.float32)[위치]
    for 자리 in (1, 2):
        for 곱 in (C.행렬곱K, C.행렬곱K블라스):
            np.testing.assert_array_equal(곱(x, w, np.zeros(N, np.float32), 자리수=자리), 원본[:, 위치].T)
    print(f"통과  IQ3_XXS 정수 {q.size}개 · 척도 {a.size}개")


if __name__ == "__main__":
    assert hashlib.sha256((C._IQ3XXS표 * 2).tobytes()).hexdigest() == "46e35f5a997efdee6c99ce57854c8a0d4f0ff8ca57e5e8a60c0793ea580acf5d"
    호스트 = (Path(__file__).resolve().parents[1] / "엔진/가중치K.gl").read_text("utf-8")
    assert f'반환 "{C._IQ3XXS번호.decode()}".' in 호스트
    raw = np.random.default_rng(18).integers(0, 256, (4, 2, 98), dtype=np.uint8)
    raw[:, :, :2] = np.array([1, 0.125], dtype="<f2").view(np.uint8).reshape(2, 2)
    raw[:, :, 2:66] = np.arange(512).reshape(4, 2, 64) % 256
    for j in range(64):
        h = (j % 16) << 28 | sum(((4 * j + k) % 128) << (7 * k) for k in range(4))
        raw.reshape(8, 98)[j // 8, 66 + (j % 8) * 4:70 + (j % 8) * 4] = list(struct.pack("<I", h))
    검사(raw)
    for 이름 in sys.argv[1:]:
        g = G.GGUF(이름)
        자료 = [g.원(n)[2].reshape(-1, 98)[[0, -1]] for n, (t, _, _) in g.tensors.items() if t == G.IQ3_XXS]
        검사(np.stack(자료))
