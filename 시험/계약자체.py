#!/usr/bin/env python3
"""계약의 CPU 참조(계약/정수계약.py)가 스스로 맞는지 — GPU · 모델 파일 없이(빠른 점검 · CI). 같은 계약의 서로 다른 구현을 무작위 값으로
견주고, 바탕 연산은 정확한 유리수 셈과 견준다:
  1. fma32(반올림 한 번의 곱해더하기) 대 정확한 유리수의 반올림(가까운 쪽, 같으면 짝수)
  2. 행렬곱(느린 — 자리 둘) 대 행렬곱빠른 대 행렬곱블라스 — Q8_0 · Q4_0 의 정수와 반실수 척도. 빠른 계약 F1(자리 하나)도 느린 대 블라스(#27)
  3. 행렬곱K(느린) 대 행렬곱K블라스 — Q4_K · Q5_K · Q6_K · IQ4_XS 의 날 블록(GGUF 꼴)을 만들어 풀기K 로(자리 둘 · 하나)
  4. 임베딩K 대 날 블록에서 값 하나씩 푼 것(llama.cpp 의 dequantize_row_q*_K · iq4_xs 와 같은 식) — 풀기K 의 배치도 함께 시험한다
  5. 규칙 R(31단계 — 비정규수 버림)의 곱 · 더 · 빼기 · fma32 · 나눔 · 제곱근 대 정확한 유리수 셈 — 막 정규수(2⁻¹²⁶) 둘레의 경계값과
     비정규수 입력. 스위치를 끈 IEEE 쪽(비정규수버림 = False — GPT-2 판)도 같은 자료로 IEEE 반올림과 견준다
  6. 8비트 KV(GeulPUv2 ③b-2 — 계약 F1A′, 계약.md 2.1): 저장(팔비트KV) 대 정확한 유리수 계산, 스케일이 2 의 거듭제곱일 때 어텐션 대
     ③b-1 의 에뮬레이션, 어텐션(numpy) 대 계약 문장을 행 하나씩 옮긴 계산
  7. 빠른 어텐션 계약 F2(계약.md 2.2): 지수2 · q 의 자리 둘(지수를 헤드마다) · 값의 저장(스케일을 헤드마다) 대 정확한 유리수 계산,
     어텐션F2(numpy) 대 계약 문장을 행 하나씩 옮긴 계산(그룹 둘)
  8. Qwen3.5 의 계약 4.9 · 4.10(0.12.0 12-3e): 로그1p · σ · softplus 의 오차, 열 합의 차례, GDN · 합성곱을 청크로 나눠도 같은 비트
  9. MoE 의 계약 4.11(0.12.0 12-3g): 상위 k 의 같은 값(−0 · +0), softmax(가닥 32 의 접기) · 무게 · 합 · 라우터 FMA 체인(비교용) 대 계약 문장의
     차례, 한 행의 셈이 다른 행과 상관없음
  10. Gemma 4 의 계약 4.12(0.12.0 12-3h): 상수, GeGLU · 소프트캡 대 계약 문장과 참값, 슬라이딩 윈도의 어텐션(창 ≥ 길이 = 창 없음, 창 밖의 키를
     바꿔도 같은 비트, 행 = 계약 문장대로 따로 접은 것)
  11. Jacobian lens 의 계약 5.4(#96 2단계): J곱 대 계약 문장을 칸 하나씩 옮긴 배정밀도의 차례 합 + 정확한 유리수의 규칙 R 반올림(반실수의
     비정규수 · −0 · 65504, 차례가 값을 바꾸는 상쇄, 2⁻¹²⁶ 문턱 둘레), J 파일(safetensors)의 쓰기 · 읽기와 명세대로 손으로 만든 파일, 거절
  12. deepseek2 의 계약 4.13 과 1 절의 Q5_0(0.24.0 24-2): 상수, Q5_0 풀기 대 llama.cpp 의 식, NORM RoPE 대 계약 문장 · NeoX 식, 시그모이드
     라우팅 대 계약 문장, 값의 폭이 키와 다른 어텐션
  13. Gemma 3 의 계약 4.14(0.24.0): 상수, 슬라이딩 윈도 층의 규칙, 선형 스케일링의 RoPE 표, 점수 스케일 1/16 의 어텐션
  14. Gemma 4 E2B · E4B 의 계약 4.12 의 7 ~ 9(0.24.0 의 24-5): 상수, 층마다의 입력(PLE) 대 계약 문장 · llama.cpp 의 접은 식, KV 공유 층이 보는 층
  15. BF16 텐서 코어 계약 1.4(GeulPUv2 BF16 행렬곱 B1): BF16로 대 정확한 유리수, 텐서곱합(계열 H · A) 대 계약 문장을 항 하나씩 옮긴 유리수 셈과
     하드웨어 출력(시험/bf16텐서경우.json — H100 · RTX 4070 Ti), 행렬곱BF16 의 열 청크 · 다른 행 · 0 채우기
  16. 텐서 코어 어텐션 계약 2.3(GeulPUv2 텐서 코어 어텐션 A1): F16로 대 정확한 유리수 · F16넘침, 텐서곱합(F16 피연산자, 계열 H · A) 대 계약
     문장을 항 하나씩 옮긴 유리수 셈, 어텐션F16 대 계약 문장을 행 하나씩 옮긴 계산(그룹 둘), 한 행을 생성 스텝처럼 따로 셈해도 같은 비트
  17. Qwen4 의 계약 4.16(0.26.0 26-1): 흐름 정규화 · 섞기 · 주입 무게 · 더하기 · 블록 평균 · 인덱서 점수 · PLE 게이트 · 간격 있는 합성곱 대
     계약 문장(칸 하나씩), QSA 고르기(2,051 토큰까지는 모든 키 · 예산 · 같은 점수의 차례), 선택한 어텐션(창의 마스크 = 창, 모든 키 = 선택 없음,
     고르지 않은 키를 바꿔도 같은 비트), n-gram 행 대 transformers 의 식을 옮긴 계산 · 청크로 나눠도 같은 행
활성값은 블록마다 크기가 다르게(2^−20 … 2^20) 하고, 0 인 블록 · 최댓값이 2 의 거듭제곱인 블록을 섞는다.

  python -I -X utf8 시험/계약자체.py
마지막 줄 "계약 자체 시험: 모두 통과"(종료 0) 또는 "못 미침"(종료 1).
"""
import decimal
import json
import math
import os
import struct
import sys
import tempfile
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "계약"))
import 정수계약 as C        # noqa: E402
import jlens읽기 as JL      # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gemma4수학 as GM     # noqa: E402 — 윈도층들(계약 4.14 의 1)

f32 = np.float32
실패 = []


def 확인(이름, 같음, 덧=""):
    print(f"{'통과' if 같음 else '못 미침'}  {이름}{(' — ' + 덧) if 덧 else ''}", flush=True)
    if not 같음:
        실패.append(이름)


def 다른칸(a, b):
    a = np.asarray(a, f32).view(np.int32)
    b = np.asarray(b, f32).view(np.int32)
    assert a.shape == b.shape, (a.shape, b.shape)
    return int(np.count_nonzero(a != b))


def 반올림32(r):
    """정확한 유리수 r → 가장 가까운 짧은실수(같으면 짝수) — 정규 범위(지수 −126 … 127)와 버금정규."""
    if r == 0:
        return f32(0.0)
    부호 = -1 if r < 0 else 1
    r = abs(r)
    e = r.numerator.bit_length() - r.denominator.bit_length()
    if Fraction(2) ** e > r:
        e -= 1
    밑 = max(e, -126) - 23                                          # 이 자리의 ulp = 2^밑
    q = r / (Fraction(2) ** 밑)
    n = q.numerator // q.denominator
    나머지 = q - n
    if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and n % 2 == 1):
        n += 1
    return f32(부호 * n * 2.0 ** 밑)                                 # fp64 로 정확(24 비트 · 2 의 거듭제곱) → 짧은실수로 정확


def 반올림R(r, 영음수=False):
    """정확한 유리수 r → 규칙 R 의 짧은실수: 가수 24 비트로(지수 제한 없이) 반올림, 크기가 2⁻¹²⁶ 보다 작으면 부호를 지킨 0.
    r 이 0 이면 영음수 가 부호(IEEE 의 정확한 0 의 부호)."""
    if r == 0:
        return f32(-0.0) if 영음수 else f32(0.0)
    부호 = -1 if r < 0 else 1
    a = abs(r)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    밑 = e - 23
    q = a / (Fraction(2) ** 밑)
    n = q.numerator // q.denominator
    나머지 = q - n
    if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and n % 2 == 1):
        n += 1
    v = n * Fraction(2) ** 밑
    if v < Fraction(1, 2 ** 126):
        return f32(-0.0) if 부호 < 0 else f32(0.0)
    if v >= Fraction(2) ** 128:
        return f32(부호 * np.inf)
    return f32(부호 * float(v))


def 반올림I(r, 영음수=False):
    """정확한 유리수 r → IEEE 짧은실수(비정규수 그대로) — 반올림32 에 0 의 부호를 더한 것."""
    if r == 0:
        return f32(-0.0) if 영음수 else f32(0.0)
    v = 반올림32(r)
    return (f32(-0.0) if r < 0 else f32(0.0)) if v == 0 else v       # 0 으로 반올림되면 부호를 지킨다(반올림32 는 부호를 잃는다)


def 활성값(r, M, K):
    """[M][K] 짧은실수 — 블록(32 칸)마다 크기를 2^−20 … 2^20 로, 0 인 블록과 최댓값이 2 의 거듭제곱인 블록을 섞는다."""
    x = r.standard_normal((M, K)).astype(np.float64)
    크기 = 2.0 ** r.integers(-20, 21, (M, K // 32))
    x = (x.reshape(M, K // 32, 32) * 크기[:, :, None]).reshape(M, K)
    x[0, :32] = 0.0                                                 # 0 인 블록
    x[1, 32:64] = 0.0
    x[1, 40] = 2.0 ** 7                                             # 최댓값이 2 의 거듭제곱
    x[2, 64:96] = -(2.0 ** -3)
    return x.astype(f32)


def 반실수(r, 모양, 아래, 위):
    """[아래, 위) 의 크기 · 부호 섞인 반실수 값(짧은실수로)."""
    v = r.uniform(아래, 위, 모양) * np.where(r.random(모양) < 0.2, -1.0, 1.0)
    return v.astype(np.float16).astype(f32)


def 시험_fma32(r):
    n = 4000
    a = (r.standard_normal(n) * 2.0 ** r.integers(-30, 30, n)).astype(f32)
    b = (r.standard_normal(n) * 2.0 ** r.integers(-30, 30, n)).astype(f32)
    c = (r.standard_normal(n) * 2.0 ** r.integers(-60, 60, n)).astype(f32)
    c[:500] = (-(a[:500].astype(np.float64) * b[:500])).astype(f32)  # 거의 지워지는 경우
    c[500:1000] = 0.0
    got = C.fma32(a, b, c)
    want = np.array([반올림R(Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))) for i in range(n)], f32)
    d = 다른칸(got, want)
    확인("fma32 — 정확한 유리수의 반올림", d == 0, f"{n} 개 중 다른 칸 {d}")


def 시험_행렬곱(r):
    M, K, N = 9, 256, 40
    x = 활성값(r, M, K)
    치 = r.standard_normal(N).astype(f32)
    for 이름, 아래, 위 in (("Q8_0", -127, 128), ("Q4_0", -8, 8)):
        q = r.integers(아래, 위, (K, N)).astype(np.int64)
        d = 반실수(r, (K // 32, N), 1e-4, 0.05)
        느린 = C.행렬곱(x, q, d, 치, 자리수=2)
        빠른 = C.행렬곱빠른(x, q, d, 치)
        블라스 = C.행렬곱블라스(x, q.T.astype(np.int8), d.T, 치, 일꾼=2)
        확인(f"행렬곱 {이름} — 느린 대 빠른", 다른칸(느린, 빠른) == 0, f"다른 칸 {다른칸(느린, 빠른)} / {M * N}")
        확인(f"행렬곱 {이름} — 느린 대 블라스", 다른칸(느린, 블라스) == 0, f"다른 칸 {다른칸(느린, 블라스)} / {M * N}")
        # #27 — 빠른 계약 F1(선형층의 자리 하나 — 계약.md 1.2): 느린 대 블라스(repro_check · 시험/참조7B.py --빠른 이 쓰는 길)
        느린1 = C.행렬곱(x, q, d, 치, 자리수=1)
        블라스1 = C.행렬곱블라스(x, q.T.astype(np.int8), d.T, 치, 일꾼=2, 자리수=1)
        확인(f"행렬곱 {이름} 자리 하나 — 느린 대 블라스", 다른칸(느린1, 블라스1) == 0, f"다른 칸 {다른칸(느린1, 블라스1)} / {M * N}")
        확인(f"행렬곱 {이름} — 자리 하나와 둘이 다르다(자리수가 실제로 쓰인다)", 다른칸(느린1, 느린) > 0, f"다른 칸 {다른칸(느린1, 느린)} / {M * N}")


def 날블록(r, t, N, KS):
    """GGUF k-양자화의 날 바이트 [N][KS][블록 바이트] — d · m 은 유한한 반실수, 나머지는 무작위 바이트(1.0.0 1-6c — IQ4_XS 23 도)."""
    bb = {12: 144, 13: 176, 14: 210, 23: 136}[t]
    raw = r.integers(0, 256, (N, KS, bb)).astype(np.uint8)
    if t == 23:
        raw[:, :, 0:2] = 반실수(r, (N, KS), 1e-5, 0.002).astype(np.float16)[..., None].view(np.uint8)
    elif t in (12, 13):
        raw[:, :, 0:2] = 반실수(r, (N, KS), 1e-4, 0.02).astype(np.float16)[..., None].view(np.uint8)
        raw[:, :, 2:4] = 반실수(r, (N, KS), 1e-4, 0.02).astype(np.float16)[..., None].view(np.uint8)
    else:
        raw[:, :, 208:210] = 반실수(r, (N, KS), 1e-5, 0.002).astype(np.float16)[..., None].view(np.uint8)
    return raw.reshape(-1)


def 값하나씩(t, raw, N, K):
    """날 블록 → 값 [N][K] (짧은실수) — llama.cpp 의 dequantize_row_q4_K · q5_K · q6_K · iq4_xs 와 같은 식을 칸마다(풀기K 와 따로 쓴 것)."""
    bb = {12: 144, 13: 176, 14: 210, 23: 136}[t]
    bl = np.asarray(raw).reshape(N, K // 256, bb)
    y = np.zeros((N, K), f32)
    코드북 = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]    # llama.cpp 의 kvalues_iq4nl
    for n in range(N):
        for s in range(K // 256):
            b = bl[n, s]
            o = 256 * s
            if t == 23:                                             # 1.0.0 1-6c — IQ4_XS(dequantize_row_iq4_xs)
                d = f32(b[0:2].view(np.float16)[0])
                sh = int(b[2]) | (int(b[3]) << 8)
                for ib in range(8):
                    ls = ((int(b[4 + ib // 2]) >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
                    dl = f32(d * f32(ls - 32))
                    for j in range(16):
                        q = int(b[8 + 16 * ib + j])
                        y[n, o + 32 * ib + j] = f32(dl * f32(코드북[q & 15]))
                        y[n, o + 32 * ib + 16 + j] = f32(dl * f32(코드북[q >> 4]))
            elif t in (12, 13):
                d = f32(b[0:2].view(np.float16)[0])
                m = f32(b[2:4].view(np.float16)[0])
                sc = [int(v) for v in b[4:16]]

                def 척(j):
                    if j < 4:
                        return sc[j] & 63, sc[j + 4] & 63
                    return (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
                qs = b[16:144] if t == 12 else b[48:176]
                qh = b[16:48] if t == 13 else None
                for c in range(4):                                  # 값 64 개 = 아래블록 2c · 2c + 1
                    for h in range(2):
                        sv, mv = 척(2 * c + h)
                        a_ = f32(d * f32(sv))
                        b_ = f32(m * f32(mv))
                        for l in range(32):
                            q = (int(qs[32 * c + l]) >> (4 * h)) & 15
                            if t == 13:
                                q |= ((int(qh[l]) >> (2 * c + h)) & 1) << 4
                            y[n, o + 64 * c + 32 * h + l] = f32(f32(a_ * f32(q)) - b_)
            else:
                ql, qh = b[0:128], b[128:192]
                sc = b[192:208].view(np.int8)
                d = f32(b[208:210].view(np.float16)[0])
                for h in range(2):                                  # 값 128 개마다
                    for l in range(32):
                        i = l // 16
                        q1 = ((int(ql[64 * h + l]) & 15) | (((int(qh[32 * h + l]) >> 0) & 3) << 4)) - 32
                        q2 = ((int(ql[64 * h + l + 32]) & 15) | (((int(qh[32 * h + l]) >> 2) & 3) << 4)) - 32
                        q3 = ((int(ql[64 * h + l]) >> 4) | (((int(qh[32 * h + l]) >> 4) & 3) << 4)) - 32
                        q4 = ((int(ql[64 * h + l + 32]) >> 4) | (((int(qh[32 * h + l]) >> 6) & 3) << 4)) - 32
                        for k, q in ((0, q1), (2, q2), (4, q3), (6, q4)):
                            a_ = f32(d * f32(int(sc[8 * h + i + k])))
                            y[n, o + 128 * h + 16 * k + l] = f32(a_ * f32(q))
    return y


def 시험_K(r):
    M, K, N = 7, 512, 24
    x = 활성값(r, M, K)
    치 = r.standard_normal(N).astype(f32)
    for t, 이름 in ((12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"), (23, "IQ4_XS")):
        raw = 날블록(r, t, N, K // 256)
        w = C.풀기K(t, raw, N, K)
        느린 = C.행렬곱K(x, w, 치)
        블라스 = C.행렬곱K블라스(x, w, 치, 일꾼=2)
        확인(f"행렬곱K {이름} — 느린 대 블라스", 다른칸(느린, 블라스) == 0, f"다른 칸 {다른칸(느린, 블라스)} / {M * N}")
        느린1 = C.행렬곱K(x, w, 치, 자리수=1)                                                     # #27 — 빠른 계약 F1
        블라스1 = C.행렬곱K블라스(x, w, 치, 일꾼=2, 자리수=1)
        확인(f"행렬곱K {이름} 자리 하나 — 느린 대 블라스", 다른칸(느린1, 블라스1) == 0, f"다른 칸 {다른칸(느린1, 블라스1)} / {M * N}")
        ids = np.arange(N)
        풀린 = C.임베딩K(w, ids)
        하나씩 = 값하나씩(t, raw, N, K)
        확인(f"임베딩K {이름} — 날 블록에서 값 하나씩", 다른칸(풀린, 하나씩) == 0, f"다른 칸 {다른칸(풀린, 하나씩)} / {N * K}")


def 시험_IQ4_NL():
    표 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)
    블 = np.zeros((2, 2, 18), np.uint8)
    d = np.array([[0.03125, -2], [0.5, 2 ** -24]], "<f2")
    블[:, :, :2] = d.view(np.uint8).reshape(2, 2, 2)
    블[:, :, 2:] = np.arange(16) + 16 * np.arange(15, -1, -1)
    q, 척 = C.풀기IQ4_NL(블.ravel(), 2, 64)
    확인("IQ4_NL 코드북 · 상하위 니블 · 척도", np.array_equal(q, np.tile(np.r_[표, 표[::-1]], (2, 2))) and np.array_equal(척, d))


def 시험_최솟값(t):
    # 상위 비트와 두 니블 방향, d = 0인 상수 블록, 서로 다른 양/음의 m.
    이름 = "Q4_1" if t == 3 else "Q5_1"
    raw = np.zeros((2, 3, 20 if t == 3 else 24), np.uint8)
    q = np.arange(192, dtype=np.uint8).reshape(2, 3, 32) * 11 % (16 if t == 3 else 32)
    d = np.array([[0, .0625, 1], [.125, 2, .03125]], np.float16)
    m = np.array([[-1, 1, -5], [-3, 0, 2]], np.float16)
    raw[:, :, :4] = np.stack([d, m], axis=2).view(np.uint8)
    if t == 7:
        raw[:, :, 4:8] = np.packbits(q >> 4, axis=2, bitorder="little")
    raw[:, :, -16:] = (q[:, :, :16] & 15) | (q[:, :, 16:] << 4)
    w = C.풀기K(t, raw, 2, 96)
    확인(f"{이름} 정수와 d · m", w[0] == 이름 and np.array_equal(w[1], q.reshape(2, 96)) and np.array_equal(w[2], d) and np.array_equal(w[3], -m))
    x = np.eye(96, dtype=f32)
    기대 = (q * d.astype(f32)[:, :, None] + m[:, :, None]).reshape(2, 96).T
    for 곱 in (C.행렬곱K, C.행렬곱K블라스):
        확인(f"{이름} {곱.__name__} — 단위행렬", 다른칸(곱(x, w, np.zeros(2, f32)), 기대) == 0)


def _경계자료(r):
    """막 정규수 둘레의 짧은실수 a, b, c (탐침31_셈.py 의 경계 꼴을 줄인 것)."""
    작 = 2.0 ** -126
    부 = lambda x: -x if r.random() < 0.5 else x          # noqa: E731
    비정규 = lambda: 부(float(r.integers(1, 1 << 23)) * 2.0 ** -149)        # noqa: E731
    곱, 더, fma, 나 = [], [], [], []
    for k in list(range(1, 41)) + list(range(1440, 1461)) + list(range(2040, 2061)):   # a·b = 2⁻¹²⁶ − k²·2⁻¹⁷²
        a, b = 부(((1 << 23) + k) * 2.0 ** -24), 부(((1 << 24) - 2 * k) * 2.0 ** -149)
        곱.append((a, b, 0.0))
        fma.append((a, b, 부(0.0)))
    for j in range(1, 17):                                  # 2⁻¹²⁶ − j·2⁻¹⁵⁰
        곱.append((부(((1 << 24) - j) * 2.0 ** -24), 부(작), 0.0))
        나.append((부(((1 << 24) - j) * 2.0 ** -24), 부(2.0 ** 126), 0.0))
    for _ in range(200):
        곱.append((비정규(), 부(2.0 ** float(r.integers(0, 40))), 0.0))                     # 비정규수 입력
        a = 부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -149)
        b = -np.sign(a) * float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -149
        더.append((a, float(b), 0.0))                                                        # 상쇄로 비정규수
        더.append((비정규(), 부(float(r.integers(1 << 23, 1 << 26)) * 2.0 ** -149), 0.0))       # 비정규수 + 작은 정규수
        x = 부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -86)
        y = 부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -86)                               # x·y ≈ 2⁻¹²⁴, c 로 2⁻¹²⁶ 근처까지 지운다
        p = Fraction(x) * Fraction(y)
        q = Fraction(float(반올림R(p)))
        c = float(np.sign(float(p)) * float(r.choice([(1 << 23) - 4, 1 << 23, 1 << 23, (1 << 23) + 4])) * 2.0 ** -149 - float(q))
        if f32(c) == c:
            fma.append((x, y, c))
        n = int(r.integers((1 << 24) + 1, 1 << 25)) | 1                                     # 곱이 정확히 한가운데 — c 의 부호로 갈린다
        pf = next((t for t in range(3, 4096, 2) if n % t == 0), None)
        if pf is not None and n // pf < (1 << 24):
            fma.append((부(pf * 2.0 ** -12), (n // pf) * 2.0 ** -12, 비정규()))
        나.append((부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -149 * 2.0 ** float(r.integers(0, 16))),
                  부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** float(r.integers(-22, 8))), 0.0))  # 몫이 비정규수 둘레
        나.append((비정규(), 부(float(r.integers(1 << 23, 1 << 24)) * 2.0 ** -40), 0.0))            # 비정규수 나뉨수
    근 = [(abs(비정규()), 0.0, 0.0) for _ in range(100)] + [(0.0, 0.0, 0.0), (-0.0, 0.0, 0.0)]
    return {"곱": 곱, "더": 더, "fma32": fma, "나눔": 나, "제곱근": 근}


def _정확(연산, a, b, c, 규칙R):
    """한 칸의 기대값 — 규칙R 이면 입력의 비정규수를 부호를 지킨 0 으로 읽고 반올림R, 아니면 반올림I."""
    작 = 2.0 ** -126
    if 규칙R:
        a, b, c = ((-0.0 if np.signbit(v) else 0.0) if (v != 0 and abs(v) < 작) else v for v in (a, b, c))
    음 = lambda v: bool(np.signbit(v))                     # noqa: E731
    반 = 반올림R if 규칙R else 반올림I
    A, B, C_ = Fraction(a), Fraction(b), Fraction(c)
    if 연산 == "곱":
        return 반(A * B, 음(a) != 음(b))
    if 연산 == "더":
        return 반(A + B, 음(a) and 음(b))
    if 연산 == "fma32":
        return 반(A * B + C_, (음(a) != 음(b)) and 음(c))
    if 연산 == "나눔":
        return 반(A / B, 음(a) != 음(b))
    return f32(np.sqrt(np.float64(a))) if a != 0 else f32(a)     # 제곱근: 입력이 정규수면 fp64 의 √ 를 짧은실수로 — 바른 반올림(53 ≥ 2·24 + 2)


def 시험_규칙R(r):
    자료 = _경계자료(r)
    for 규칙R in (True, False):
        C.비정규수버림 = 규칙R
        for 연산, 칸 in 자료.items():
            a, b, c = (np.array([t[i] for t in 칸], f32) for i in range(3))
            if 연산 == "곱":
                got = C.곱(a, b)
            elif 연산 == "더":
                got = C.더(a, b)
            elif 연산 == "fma32":
                got = C.fma32(a, b, c)
            elif 연산 == "나눔":
                got = C.나눔(a, b)
            else:
                got = C.제곱근(a)
            want = np.array([_정확(연산, float(a[i]), float(b[i]), float(c[i]), 규칙R) for i in range(len(칸))], f32)
            d = 다른칸(got, want)
            확인(f"규칙 {'R' if 규칙R else 'IEEE'} — {연산} 경계값", d == 0, f"{len(칸)} 개 중 다른 칸 {d}")
    C.비정규수버림 = True
    # 빼기는 더(a, −b)
    a = np.array([t[0] for t in 자료["더"]], f32)
    b = np.array([t[1] for t in 자료["더"]], f32)
    d = 다른칸(C.빼기(a, -b), C.더(a, b))
    확인("규칙 R — 빼기 = 더(a, −b)", d == 0, f"다른 칸 {d}")


def 시험_머리정규화(r):
    """37단계 — 머리마다 Q · K 정규화(계약 4.6): (1) 판의 차례(워프 하나 = 머리 하나, 레인 l 이 d = l + 32·i — 64 접기를 둘로 나눠
    a = p_l + p_{l+64} · b = p_{l+32} + p_{l+96}, 32 접기 a + b, 셔플 xor 16 · 8 · 4 · 2 · 1)가 계약의 접기(rms정규화 를 D = 128 로)와
    비트까지 같고 모든 레인이 같은 S 를 갖는지, (2) fp64 의 정규화와의 상대 오차(공식이 맞는지 — 크기를 넓게)."""
    hd, eps = 128, 1e-6
    m = 4096
    x = (r.standard_normal((m, hd)) * 10.0 ** r.uniform(-25, 17, (m, 1))).astype(f32)
    x[:8] = 0                                                         # 0 인 머리
    x[8:16, ::3] = 0                                                  # 칸 몇이 0
    x[16:24] = (r.standard_normal((8, hd)) * 2.0 ** -140).astype(f32)  # 비정규수 입력
    x[24:32, :5] = (2.0 ** r.integers(-126, 60, (8, 5))).astype(f32)  # 2 의 거듭제곱
    w = (r.standard_normal(hd) * 2).astype(f32)
    w[:4] = (1.0, -1.0, 0.0, 2.0 ** -20)
    계약 = C.머리정규화(x.reshape(m // 8, 8 * hd), w, eps).reshape(m, hd)
    p = C.곱(x, x)
    s = C.더(C.더(p[:, 0:32], p[:, 64:96]), C.더(p[:, 32:64], p[:, 96:128]))
    for k in (16, 8, 4, 2, 1):
        s = C.더(s, s[:, np.arange(32) ^ k])
    레인같음 = int(np.count_nonzero((s.view(np.int32) != s[:, :1].view(np.int32)).any(1)))
    rr = C.나눔(f32(1), C.제곱근(C.더(C.나눔(s[:, 0], f32(hd)), f32(eps))))
    판 = C.곱(C.곱(x, rr[:, None]), w[None, :])
    d = 다른칸(계약, 판)
    확인("머리 정규화 — 판의 차례(64 접기를 둘로 · 셔플 xor) 대 계약의 접기", d == 0 and 레인같음 == 0,
         f"{m} 머리 중 다른 칸 {d}, 레인끼리 S 가 다른 머리 {레인같음}")
    x64 = x.astype(np.float64)
    y64 = x64 / np.sqrt((x64 * x64).mean(1, keepdims=True) + float(f32(eps))) * w.astype(np.float64)[None, :]
    정상 = np.abs(x64).max(1) > 1e-15                                  # x · x 가 버려지지 않는 머리(규칙 R 의 경계 밖)
    상대 = np.abs(계약[정상].astype(np.float64) - y64[정상]) / np.maximum(np.abs(y64[정상]), 1e-30)
    상대 = np.where(np.abs(y64[정상]) > 1e-30, 상대, 0)
    확인("머리 정규화 — fp64 의 정규화와의 상대 오차 ≤ 2⁻¹⁹", float(상대.max()) <= 2.0 ** -19,
         f"머리 {int(정상.sum())} · 최대 {float(상대.max()):.2e} · 가운데 {float(np.median(상대)):.2e}")


def 시험_로그확률(r):
    """38단계 — 로그확률(계약 5.2): 적힌 exp 의 배열판 대 하나판, 적힌 log 대 바르게 반올림한 ln(1 ulp 안), numpy 판 대 한 칸씩
    (16 구간의 차례 · 상위 k), Σ exp ≈ 1 — 계약/로그확률.py 의 자체시험."""
    import 로그확률 as LP          # noqa: E402 — 계약/ 은 위에서 sys.path 에 넣었다

    def 알림(줄):
        됨 = 줄.startswith("통과")
        이름, _, 덧 = 줄.partition("  ")[2].partition(" — ")
        확인(f"로그확률 — {이름}", 됨, 덧)
    LP.자체시험(r, 알림)


def _가까운정수(r):
    """정확한 유리수 r → 가장 가까운 정수(같으면 짝수)."""
    n = r.numerator // r.denominator
    나머지 = r - n
    return n + 1 if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and n % 2 == 1) else n


def _스케일2(r, n, hd):
    """[n][hd] fp32 — 블록(값 32 개)마다 정수 m(|m| ≤ 127, 한 값은 ±127) × 2^k(k −10 … −5) 라 8비트 KV 의 스케일 s = 2^k 이고 n · s = x 다.
    블록 몇은 0."""
    m = r.integers(-127, 128, (n, hd // 32, 32))
    m[np.arange(n)[:, None], np.arange(hd // 32)[None, :], r.integers(0, 32, (n, hd // 32))] = np.where(r.random((n, hd // 32)) < 0.5, -127, 127)
    m[r.random((n, hd // 32)) < 0.03] = 0
    return (m * 2.0 ** r.integers(-10, -4, (n, hd // 32, 1))).reshape(n, hd).astype(f32)


def 시험_KV8(r):
    """GeulPUv2 ③b-2 — 8비트 KV(계약 F1A′, 계약.md 2.1)."""
    # 1. 저장 — 팔비트KV 대 정확한 유리수 계산(규칙 R 의 반올림), n · s 대 에뮬레이션(팔비트)
    x = 활성값(r, 40, 128)
    x[3, :32] = (r.standard_normal(32) * 2.0 ** -140).astype(f32)              # 비정규수만 — 0 으로 읽는다
    x[4, :32] = (r.standard_normal(32) * 2.0 ** -124).astype(f32)              # m / 127 이 2⁻¹²⁶ 아래 — s = 0
    x[4, 32:64] = (r.standard_normal(32) * 2.0 ** -117).astype(f32)            # s 가 막 정규수 둘레
    x[5, :32] = (r.standard_normal(32) * 2.0 ** 120).astype(f32)
    x[6, :32] = _스케일2(r, 1, 32)[0]                                         # 스케일이 2 의 거듭제곱
    n, s = C.팔비트KV(x)
    nw = np.zeros_like(n)
    sw = np.zeros_like(s)
    for i in range(x.shape[0]):
        for b in range(x.shape[1] // 32):
            블록 = [Fraction(float(v)) if abs(float(v)) >= 2.0 ** -126 else Fraction(0) for v in x[i, 32 * b:32 * b + 32]]
            sw[i, b] = 반올림R(max(abs(v) for v in 블록) / 127)
            if sw[i, b] > 0:
                nw[i, 32 * b:32 * b + 32] = [_가까운정수(Fraction(float(반올림R(v / Fraction(float(sw[i, b])))))) for v in 블록]
    dn, ds = int(np.count_nonzero(n != nw)), 다른칸(s, sw)
    확인("8비트 KV — 저장(팔비트KV) 대 정확한 유리수 계산", dn == 0 and ds == 0 and np.abs(n).max() <= 127,
         f"n 불일치 {dn} / {n.size}, s 불일치 {ds} / {s.size}")
    y = C.곱(n.astype(f32), np.repeat(s, 32, 1))
    확인("8비트 KV — n · s 대 에뮬레이션(팔비트)", bool(np.array_equal(y, C.팔비트(x))), "값 비교(0 의 부호는 보지 않음)")
    # 2. 스케일이 2 의 거듭제곱이고 값의 크기가 보통이면 어텐션이 ③b-1 의 에뮬레이션과 비트까지 같다 — 타일 · 그룹 병합까지(위치 1100 =
    #    그룹 둘). 점수 폭이 아주 넓으면 e′ 가 16비트 형식의 지수 −98 아래로 내려가 둘이 다를 수 있다(계약.md 2.1).
    for hd, 길이 in ((64, 150), (128, 1100)):
        q = (r.standard_normal((길이, hd)) * 2.0 ** r.integers(-8, -2, (길이, 1))).astype(f32)
        k, v = _스케일2(r, 길이, hd), _스케일2(r, 길이, hd)
        C.KV8 = True
        얻음 = C.어텐션(q, k, v)
        C.KV8, C.어텐션한자리 = False, "kv8"
        기대 = C.어텐션(q, k, v)
        C.어텐션한자리 = ""
        d = 다른칸(얻음, 기대)
        확인(f"8비트 KV — 스케일이 2 의 거듭제곱일 때 어텐션 대 에뮬레이션(헤드 크기 {hd}, 위치 {길이})", d == 0, f"불일치 {d} / {얻음.size}")
    # 3. 어텐션(numpy) 대 계약 문장(2.1 · 2 절 3 · 4 절 1)을 행 하나씩 옮긴 계산 — 타일 하나(위치 64), 스케일은 2 의 거듭제곱이 아니다
    hd, 길이 = 128, 64
    q, k, v = 활성값(r, 길이, hd), 활성값(r, 길이, hd), 활성값(r, 길이, hd)
    C.KV8 = True
    얻음 = C.어텐션(q, k, v)
    C.KV8 = False
    nk, sk = C.팔비트KV(k)
    nv, sv = C.팔비트KV(v)
    D, Eq = C.자리로(q, 2)
    nq, Pq = D[1] * 256 + D[0], C.거듭제곱(Eq)
    c = C.점수눈금(hd)
    기대 = np.zeros((길이, hd), f32)
    for p in range(길이):
        st = np.zeros(p + 1, f32)
        for t in range(p + 1):
            z = None
            for b in range(hd // 32):
                u = f32(int(np.dot(nq[p, 32 * b:32 * b + 32], nk[t, 32 * b:32 * b + 32])))        # 정확한 정수 합 → 반올림 하나
                a = C.곱(u, Pq[p, b])
                z = C.곱(a, sk[t, b]) if b == 0 else C.fma32(a, sk[t, b], z)
            st[t] = C.곱(z, c)
        e = C.적힌지수(C.빼기(st, st.max()))
        l = f32(sum(int(np.rint(C.곱(ei, f32(8388608.0)))) for ei in e)) * f32(2.0 ** -23)
        o = np.zeros(hd, f32)
        for b in range(hd // 32):
            ep = np.zeros(64, f32)
            ep[:p + 1] = C.곱(e, sv[:p + 1, b])
            uj = []
            for j in (0, 32):
                ne, Ee = C.e자리(ep[None, j:j + 32])
                u = [f32(int(np.dot(ne[0], nv[j:j + 32, d]))) for d in range(32 * b, 32 * b + 32)]
                uj.append((np.array(u, f32), C.거듭제곱(Ee[0, 0])))
            (u0, P0), (u1, P1) = uj
            o[32 * b:32 * b + 32] = C.fma32(u1, P1, C.곱(u0, P0))
        기대[p] = C.나눔(o, l)
    d = 다른칸(얻음, 기대)
    확인("8비트 KV — 어텐션 대 계약 문장을 행 하나씩 옮긴 계산(헤드 크기 128, 위치 64)", d == 0, f"불일치 {d} / {얻음.size}")


def _바닥로그2(m):
    """양의 유리수 m 의 ⌊log₂ m⌋."""
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fraction(2) ** e > m:
        e -= 1
    elif Fraction(2) ** (e + 1) <= m:
        e += 1
    return e


def _지수2정확(x):
    """계약.md 2.2 의 4(지수2)를 정확한 유리수 셈과 규칙 R 의 반올림으로 — 연산 하나마다 반올림 하나(곱해더하기는 곱을 반올림하지 않는다)."""
    F = lambda v: Fraction(float(v))                                       # noqa: E731 — 짧은실수 → 정확한 유리수
    xc = max(F(x), Fraction(-126))
    t = 반올림R(xc + 12582912)
    r = 반올림R(xc - F(반올림R(F(t) - 12582912)))
    rf = F(r)
    c = [Fraction(float(v)) for v in C._k2]                                  # c₅ … c₁ (fp32)
    p = Fraction(float(반올림R(c[0] * rf + c[1])))
    for ck in c[2:]:
        p = Fraction(float(반올림R(p * rf + ck)))
    p = 반올림R(p * rf + 1)
    bits = (int(np.float32(p).view(np.int32)) + (int(np.float32(t).view(np.int32)) << 23)) & 0xFFFFFFFF
    return np.uint32(bits).view(f32)


def 시험_F2(r):
    """GeulPUv2 빠른 어텐션 계약 F2(계약.md 2.2)."""
    # 1. 지수2 대 정확한 유리수 셈 — 넓은 범위, 반올림 경계(n ± ½), 자르기(−126) 둘레, 0
    xs = np.concatenate([-(r.random(3000) * 30).astype(f32), -(r.random(500) * 0.6).astype(f32),
                         np.array([0.0, -0.5, -1.5, -2.5, -125.6, -126.0, -126.4, -300.0, -3.0e38], f32),
                         (np.arange(1, 200) * -0.5 + r.standard_normal(199) * 1e-6).astype(f32)]).astype(f32)
    얻음 = C.지수2(xs)
    기대 = np.array([_지수2정확(x) for x in xs], f32)
    d = 다른칸(얻음, 기대)
    확인("F2 — 지수2 대 정확한 유리수 셈", d == 0, f"불일치 {d} / {xs.size}")
    # 2. 저장 — 자리로머리(q) · 팔비트KV머리(값) 대 정확한 유리수 셈
    x = 활성값(r, 30, 128)
    x[2] = 0
    x[3, 5] = (2.0 ** -140)
    D, E = C.자리로머리(x, 2)
    dw = 0
    for i in range(x.shape[0]):
        m = max(abs(Fraction(float(v))) for v in x[i])
        Ew = -98 if m == 0 else max(-98, min(100, _바닥로그2(m)))
        nw = [_가까운정수(Fraction(float(v)) * Fraction(2) ** (13 - Ew)) for v in x[i]]
        n = D[1, i] * 256 + D[0, i]
        dw += int(Ew != E[i]) + int(np.count_nonzero(n != np.array(nw)))
    확인("F2 — q 의 자리 둘(지수를 헤드마다 하나) 대 정확한 유리수 셈", dw == 0, f"불일치 {dw}")
    n, s = C.팔비트KV머리(x)
    nw = np.zeros_like(n)
    sw = np.zeros_like(s)
    for i in range(x.shape[0]):
        행 = [Fraction(float(v)) if abs(float(v)) >= 2.0 ** -126 else Fraction(0) for v in x[i]]
        sw[i] = 반올림R(max(abs(v) for v in 행) / 127)
        if sw[i] > 0:
            nw[i] = [_가까운정수(Fraction(float(반올림R(v / Fraction(float(sw[i])))))) for v in 행]
    dn, ds = int(np.count_nonzero(n != nw)), 다른칸(s, sw)
    확인("F2 — 값의 저장(헤드마다 스케일 하나) 대 정확한 유리수 셈", dn == 0 and ds == 0, f"n 불일치 {dn}, s 불일치 {ds}")
    # 3. 어텐션F2(numpy) 대 계약 문장(2.2 의 1 ~ 6, 3 절)을 행 하나씩 옮긴 계산 — 위치 1100(타일 18 · 그룹 둘, 끝 타일은 반쯤)
    hd, 길이 = 128, 1100
    q = (r.standard_normal((길이, hd)) * 2.0 ** r.integers(-6, 0, (길이, 1))).astype(f32)
    k, v = 활성값(r, 길이, hd), 활성값(r, 길이, hd)
    for 블록q in (False, True):                                     # 1.0.0 1-4 — F2B(qwen3): q 의 지수를 블록마다
        시험_F2어텐션(q, k, v, hd, 길이, 블록q)


def 시험_F2어텐션(q, k, v, hd, 길이, 블록q):
    """F2(블록q 거짓) · F2B(참)의 어텐션(numpy) 대 계약 문장을 행 하나씩 옮긴 계산."""
    C.F2, C.F2B = True, 블록q
    얻음 = C.어텐션(q, k, v)
    C.F2, C.F2B = False, False
    Dq, Eq = C.자리로(q, 2) if 블록q else C.자리로머리(q, 2)
    nq = Dq[1] * 256 + Dq[0]
    nk, sk = C.팔비트KV(k)
    nv, sv = C.팔비트KV머리(v)
    기대 = np.zeros((길이, hd), f32)
    for p in range(길이):
        qc = C.점수눈금2 if 블록q else C.곱(C.거듭제곱(Eq[p]), C.점수눈금2)
        그룹들 = []
        for g0 in range(0, p + 1, 1024):
            M = L = O = None
            for t0 in range(g0, min(g0 + 1024, p + 1), 64):
                ks = np.arange(t0, min(t0 + 64, p + 1))                         # 이 행에 보이는 타일의 키(가린 키는 지수가 0 이라 빼도 같다)
                z = None
                for b in range(hd // 32):
                    u = (nk[ks, 32 * b:32 * b + 32] @ nq[p, 32 * b:32 * b + 32]).astype(f32)
                    if 블록q:                                           # F2B — 블록마다 u · 2^(E_q,b − 13)(정확)
                        u = C.곱(u, C.거듭제곱(Eq[p, b]))
                    z = C.곱(u, sk[ks, b]) if b == 0 else C.fma32(u, sk[ks, b], z)
                st = C.곱(z, qc)
                m = st.max()
                e = C.지수2(C.빼기(st, m))
                l = f32(int(np.rint((e * f32(8388608.0)).astype(f32)).astype(np.int64).sum())) * f32(2.0 ** -23)
                ep = C.곱(e, sv[ks])
                mm = float(ep.max())
                E = -98 if mm == 0 else max(-98, min(100, int(np.frexp(mm)[1]) - 1))
                ne = np.rint(ep.astype(np.float64) * 2.0 ** (13 - E)).astype(np.int64)
                U = (ne @ nv[ks]).astype(f32)
                P = C.거듭제곱(E)
                if M is None:
                    M, L, O = m, l, C.fma32(U, P, f32(0))
                else:
                    M2 = max(M, m)
                    가, 나 = C.지수2(C.빼기(M, M2)), C.지수2(C.빼기(m, M2))
                    L = C.fma32(l, 나, C.곱(L, 가))
                    O = C.fma32(U, C.곱(P, 나), C.곱(O, 가))
                    M = M2
            그룹들.append((M, L, O))
        M, L, O = 그룹들[0]
        for m, l, o in 그룹들[1:]:
            M2 = max(M, m)
            가, 나 = C.지수2(C.빼기(M, M2)), C.지수2(C.빼기(m, M2))
            L = C.fma32(l, 나, C.곱(L, 가))
            O = C.fma32(o, 나, C.곱(O, 가))
            M = M2
        기대[p] = C.나눔(O, L)
    d = 다른칸(얻음, 기대)
    이름 = "F2B" if 블록q else "F2"
    확인(f"{이름} — 어텐션 대 계약 문장을 행 하나씩 옮긴 계산(헤드 크기 128, 위치 1100 — 그룹 둘)", d == 0, f"불일치 {d} / {얻음.size}")


def 시험_상수():
    """#27 — 커널 생성기의 RMSNorm eps 글(생성바탕.gl 의 기본 · 커널생성.gl 의 llama큰 · qwen2e5큰)이 계약(계약.md 4 절)의 짧은실수 비트와 같은가."""
    import re
    import struct
    뿌리 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    비트 = lambda 글: struct.unpack("<I", struct.pack("<f", float(글)))[0]          # noqa: E731 — 파이썬 float → 짧은실수(가까운 쪽)
    바탕 = re.findall(r'문자열 RMS_eps = "([0-9.]+)"', open(os.path.join(뿌리, "커널", "생성바탕.gl"), encoding="utf-8").read())
    바꿈 = re.findall(r'RMS_eps = "([0-9.]+)"', open(os.path.join(뿌리, "커널", "커널생성.gl"), encoding="utf-8").read())
    계약글 = open(os.path.join(뿌리, "계약", "계약.md"), encoding="utf-8").read()
    확인("상수 — 생성기의 기본 eps 가 짧은실수(10⁻⁶) = 0x358637BD", len(바탕) == 1 and 비트(바탕[0]) == 0x358637BD, f"{바탕}")
    확인("상수 — 생성기의 eps 10⁻⁵(llama큰 · qwen2e5큰)가 0x3727C5AC", len(바꿈) >= 1 and all(비트(x) == 0x3727C5AC for x in 바꿈), f"{바꿈}")
    확인("상수 — 계약.md 가 두 비트를 적는다", "0x358637BD" in 계약글 and "0x3727C5AC" in 계약글)


def 시험_가중치16(r):
    """0.12.0 12-3b — 계약 1.3(16비트 블록 가중치 — F16 · BF16 · F32): 바꿈 대 정확한 유리수 계산, 행렬곱16 대 계약 문장을 그대로 옮긴
    유리수 계산(정밀 · 빠른 모드, 깊이가 32 의 배수가 아닌 경우의 0 채우기), 헤드에 0 을 채워도 어텐션의 비트가 같은가."""
    N, K = 7, 100                                                    # K 100 — 0 을 채워 128
    w = 반실수(r, (N, K), 1e-6, 4.0) * (2.0 ** r.integers(-12, 4, (N, 1))).astype(f32)
    w[0, :32] = 0.0                                                  # 0 인 블록
    w[1, 32:64] = 0.0
    w[1, 40] = 2.0 ** -5                                             # 최댓값이 2 의 거듭제곱
    w[2] = (w[2].astype(np.float32).view(np.uint32) & 0xFFFF0000).view(f32)   # BF16 값
    n, E = C.가중치16(w)
    다름 = 0
    정확 = 0
    for i in range(N):
        for b in range(n.shape[1] // 32):
            칸 = [Fraction(float(v)) for v in w[i, 32 * b:32 * b + 32]] + [Fraction(0)] * max(0, 32 * b + 32 - K)
            m = max(abs(v) for v in 칸)
            if m == 0:
                e = -98
            else:
                e = m.numerator.bit_length() - m.denominator.bit_length()
                if Fraction(2) ** e > m:
                    e -= 1
                e = min(max(e, -98), 100)
            다름 += int(E[i, b] != e)
            for j, v in enumerate(칸):
                q = v * Fraction(2) ** (13 - e)
                f = q.numerator // q.denominator
                나머지 = q - f
                if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and f % 2 == 1):
                    f += 1
                다름 += int(n[i, 32 * b + j] != f)
                if m and abs(v) * 8 >= m and abs(v) >= Fraction(2) ** -14 and 32 * b + j < K and i != 2:    # F16 값: 최댓값의 1/8 이상은 그대로
                    정확 += int(Fraction(int(n[i, 32 * b + j])) * Fraction(2) ** (e - 13) != v)
    확인("가중치16 — 정확한 유리수 계산(블록 지수 · 가까운 정수, 0 채우기)", 다름 == 0, f"다른 값 {다름}")
    확인("가중치16 — F16 값 가운데 블록 최댓값의 1/8 이상은 바뀌지 않는다", 정확 == 0, f"바뀐 값 {정확}")
    M = 5
    x = 활성값(r, M, 128)[:, :K].copy()
    치 = r.standard_normal(N).astype(f32)
    for 자리수 in (2, 1):
        got = C.행렬곱16(x, n, E, 치, 자리수=자리수)
        xp = np.concatenate([x, np.zeros((M, 28), f32)], 1)
        D, Ex = C.자리로(xp, 자리수)
        nx = (D[1] * 256 + D[0]) if 자리수 == 2 else D[0]
        P = 8 * 자리수 - 3
        want = np.zeros((M, N), f32)
        for a in range(M):
            for c in range(N):
                y = Fraction(0)
                for b in range(4):
                    T = int(sum(int(nx[a, 32 * b + k]) * int(n[c, 32 * b + k]) for k in range(32)))
                    u = Fraction(float(반올림R(Fraction(T))))
                    부분 = Fraction(float(반올림R(u * Fraction(2) ** (int(Ex[a, b]) - P))))
                    y = Fraction(float(반올림R(부분 * Fraction(2) ** (int(E[c, b]) - 13) + y)))
                want[a, c] = 반올림R(y + Fraction(float(치[c])))
        d = 다른칸(got, want)
        확인(f"행렬곱16(자리 {'둘' if 자리수 == 2 else '하나'}) — 계약 문장을 그대로 옮긴 유리수 계산", d == 0, f"불일치 {d} / {M * N}")
    w2 = 반실수(r, (300, K), 1e-6, 4.0)
    n2, E2 = C.가중치16(w2)
    치2 = r.standard_normal(300).astype(f32)
    한청크 = C.행렬곱16(x, n2, E2, 치2, 칸한도=1 << 30)
    여러청크 = C.행렬곱16(x, n2, E2, 치2, 칸한도=1 << 12, 일꾼=3)
    확인("행렬곱16 — 열을 청크로 나눠도 비트가 같다", 다른칸(한청크, 여러청크) == 0, f"불일치 {다른칸(한청크, 여러청크)} / {M * 300}")
    # Gemma 4 26B BF16의 첫 층에서 16행 이상이면 192열부터 달라지던 CPU 참조 회귀.
    난수 = np.random.default_rng(26)
    입력 = 난수.standard_normal((24, 96)).astype(f32)
    값, 지수 = C.가중치16(난수.standard_normal((2048, 96)).astype(f32))
    영 = np.zeros(2048, f32)
    for 자리 in (1, 2):
        묶음 = C.행렬곱16(입력, 값, 지수, 영, 자리수=자리)
        낱개 = np.concatenate([C.행렬곱16(행[None], 값, 지수, 영, 자리수=자리) for 행 in 입력])
        d = 다른칸(묶음, 낱개)
        확인(f"행렬곱16(자리 {자리}) — 24행과 한 행씩 일치", d == 0, f"불일치 {d} / {묶음.size}")
    q, k, v = (활성값(r, 70, 64) * f32(0.01) for _ in range(3))
    채움 = lambda a: np.concatenate([a, np.zeros((a.shape[0], 32), f32)], 1)          # noqa: E731
    a = C.어텐션(q, k, v)
    b = C.어텐션(채움(q), 채움(k), 채움(v), 눈금=f32(0.125))[:, :64]
    확인("어텐션 — 헤드에 0 을 채워도(64 → 96, 같은 스케일) 비트가 같다", 다른칸(a, b) == 0, f"불일치 {다른칸(a, b)}")


def 시험_GDN(r):
    """0.12.0 12-3e — 계약 4.9 · 4.10(Qwen3.5): 로그1p 의 오차(정확한 log1p 대비 1 ulp 미만), σ · softplus 의 상대오차, _열합 대 계약 문장을
    그대로 옮긴 차례(스칼라 곱해더하기), GDN 순환 · 합성곱4 를 토큰 청크로 나눠도(상태를 넘겨) 한 번에 한 것과 비트가 같은가(실행 경로의 약속)."""
    x = np.concatenate([r.uniform(0, 1, 200000), 10.0 ** r.uniform(-30, 0, 50000),
                        [0.0, 1.0, 0.4142135, 0.41421354, 0.41421357, 2.0 ** -24, 2.0 ** -25]]).astype(f32)
    ref = np.log1p(x.astype(np.float64))
    ulp = np.abs(C.로그1p(x).astype(np.float64) - ref) / np.spacing(ref.astype(f32)).astype(np.float64)
    확인("계약 4.10 — 로그1p 의 오차 < 1 ulp([0, 1] 의 25 만 점)", ulp.max() < 1.0, f"최대 {ulp.max():.3f} ulp")
    u = (r.standard_normal(100000) * 8).astype(f32)
    ud = u.astype(np.float64)
    오차σ = np.abs(C.시그모이드(u) - 1 / (1 + np.exp(-ud))) * (1 + np.exp(-ud))
    오차sp = np.abs(C.소프트플러스(u) - np.logaddexp(0, ud)) / np.logaddexp(0, ud)
    확인("계약 4.9 · 4.10 — σ · softplus 의 상대오차 < 4 · 2⁻²⁴", 오차σ.max() < 4 * 2.0 ** -24 and 오차sp.max() < 4 * 2.0 ** -24,
         f"σ {오차σ.max():.2e} · softplus {오차sp.max():.2e}")
    H, T = 2, 29
    S = (r.standard_normal((H, 128, 128)) * 0.1).astype(f32)
    xk = r.standard_normal((H, 128)).astype(f32)
    문장 = np.empty((H, 128), f32)
    for h in range(H):
        for j in range(128):
            P = []
            for b in range(4):
                p = C.곱(S[h, 32 * b, j], xk[h, 32 * b])
                for i in range(32 * b + 1, 32 * b + 32):
                    p = C.fma32(S[h, i, j], xk[h, i], p)
                P.append(p)
            문장[h, j] = C.더(C.더(P[0], P[1]), C.더(P[2], P[3]))
    확인("계약 4.10 — 열 합(kv · o) 대 계약 문장의 차례(스칼라)", 다른칸(C._열합(S, xk), 문장) == 0)
    q, k, v = ((r.standard_normal((T, H, 128)) * 0.3).astype(f32) for _ in range(3))
    베타 = C.시그모이드(r.standard_normal((T, H)).astype(f32))
    감마 = C.적힌지수(C.곱(C.소프트플러스(r.standard_normal((T, H)).astype(f32)), f32(-0.7)))
    o1, S1 = C.GDN(q, k, v, 베타, 감마)
    oa, Sa = C.GDN(q[:11], k[:11], v[:11], 베타[:11], 감마[:11])
    ob, Sb = C.GDN(q[11:], k[11:], v[11:], 베타[11:], 감마[11:], Sa)
    확인("계약 4.10 — GDN 을 토큰 청크로 나눠도(상태를 넘겨) 비트가 같다", 다른칸(o1, np.concatenate([oa, ob])) == 0 and 다른칸(S1, Sb) == 0)
    xc = r.standard_normal((T, 96)).astype(f32)
    wc = r.standard_normal((96, 4)).astype(f32)
    y1, c1 = C.합성곱4(xc, wc)
    ya, ca = C.합성곱4(xc[:7], wc)
    yb, cb = C.합성곱4(xc[7:], wc, ca)
    확인("계약 4.10 — 합성곱을 토큰 청크로 나눠도(상태를 넘겨) 비트가 같다", 다른칸(y1, np.concatenate([ya, yb])) == 0 and 다른칸(c1, cb) == 0)


def 시험_MoE(r):
    """0.12.0 12-3g — 계약 4.11(MoE FFN): 상위 k 는 같은 값이면 작은 번호 먼저(−0 과 +0 도 같은 값), 무게 · 합 · softmax 대 계약 문장을 그대로
    옮긴 차례(스칼라), 라우터 FMA 체인 대 스칼라 체인, 한 행의 셈이 다른 행과 상관없다(행을 묶는 길과 상관없이 같은 비트)."""
    l = np.array([[1.0, 2.0, 2.0, 0.5, 2.0], [0.0, -0.0, 0.0, -1.0, 3.0]], f32)
    확인("계약 4.11 — 상위 k: 같은 값이면 작은 번호 먼저", C.상위k(l, 3).tolist() == [[1, 2, 4], [4, 0, 1]], str(C.상위k(l, 3).tolist()))
    T, E, k, D = 7, 64, 8, 48
    lg = (r.standard_normal((T, E)) * 3).astype(f32)
    lg[2, 5] = lg[2, 9]                                            # 같은 값 하나
    p = C.소프트맥스전문가(lg)
    문장p = np.empty_like(p)
    for t in range(T):
        m = lg[t].max()
        e = [C.적힌지수(C.빼기(lg[t, i], m)) for i in range(E)]
        가닥 = [f32(0)] * 32                                          # 가닥 t 의 부분합(번호 t, t + 32, … 차례), 그다음 16 부터 반씩 접기
        for i in range(E):
            가닥[i % 32] = C.더(가닥[i % 32], e[i])
        접기 = 16
        while 접기 > 0:
            가닥 = [C.더(가닥[j], 가닥[j + 접기]) for j in range(접기)]
            접기 //= 2
        S = 가닥[0]
        문장p[t] = [C.나눔(e[i], S) for i in range(E)]
    고른 = C.상위k(lg, k)
    w = C.전문가무게(p, 고른)
    문장w = np.empty_like(w)
    for t in range(T):
        pr = [p[t, 고른[t, j]] for j in range(k)]
        s_ = pr[0]
        for j in range(1, k):
            s_ = C.더(s_, pr[j])
        문장w[t] = [C.나눔(pr[j], max(s_, f32(2.0 ** -14))) for j in range(k)]
    ys = (r.standard_normal((k, T, D))).astype(f32)
    o = C.전문가합(w, ys)
    문장o = np.empty_like(o)
    for t in range(T):
        for d in range(D):
            a = C.곱(w[t, 0], ys[0, t, d])
            for j in range(1, k):
                a = C.fma32(w[t, j], ys[j, t, d], a)
            문장o[t, d] = a
    확인("계약 4.11 — softmax · 무게 · 합 대 계약 문장의 차례(스칼라)", 다른칸(p, 문장p) == 0 and 다른칸(w, 문장w) == 0 and 다른칸(o, 문장o) == 0)
    h = r.standard_normal((T, 96)).astype(f32)
    W = (r.standard_normal((E, 96)) * 0.05).astype(f32)
    lf = C.라우터FMA(h, W)
    xq = C.활성값16(h)
    문장l = np.empty_like(lf)
    for t in range(T):
        for e_ in range(E):
            a = C.곱(xq[t, 0], W[e_, 0])
            for kk in range(1, 96):
                a = C.fma32(xq[t, kk], W[e_, kk], a)
            문장l[t, e_] = a
    확인("계약 4.11 — 라우터 FMA 체인 대 계약 문장의 차례(스칼라)", 다른칸(lf, 문장l) == 0)
    둘 = C.전문가합(w[[4, 1]], ys[:, [4, 1]])
    확인("계약 4.11 — 한 행의 셈은 다른 행과 상관없다(행을 고르고 묶어도 같은 비트)", 다른칸(둘, o[[4, 1]]) == 0 and
         다른칸(C.라우터FMA(h[[6, 0]], W), lf[[6, 0]]) == 0)


def 시험_gemma4(r):
    """0.12.0 12-3h — 계약 4.12(Gemma 4): 상수의 비트, GeGLU · 소프트캡 대 계약 문장을 그대로 옮긴 차례(스칼라)와 fp64 참값에 대한 오차,
    슬라이딩 윈도의 어텐션 — 창이 길이 이상이면 창 없음과 같은 비트, 창 밖의 키를 바꿔도 행의 출력이 같은 비트, 행 하나를 계약 문장대로(보는
    키가 있는 조각 · 묶음만, 첫 것이 처음 값) 따로 접은 것과 같은 비트."""
    확인("계약 4.12 — 상수 c_a · c_b · 2/30 · √3840 의 비트",
         int(C.겔루a.view(np.int32)) == 0x3FCC422A and int(C.겔루b.view(np.int32)) == 0x3D922279 and
         int(f32(2.0 / 30.0).view(np.int32)) == 0x3D888889 and int(C.제곱근(f32(3840)).view(np.int32)) == 0x4277DEF6)
    g = np.concatenate([r.standard_normal(4000) * 3, [0.0, -0.0, 1e-30, -1e-30, 30.0, -30.0, 1e4, -1e4]]).astype(f32)
    u = r.standard_normal(len(g)).astype(f32)
    문장 = np.empty(len(g), f32)
    for i in range(len(g)):
        s = C.곱(g[i], g[i])
        t = C.곱(s, g[i])
        y = C.fma32(C.겔루b, t, C.곱(C.겔루a, g[i]))
        문장[i] = C.곱(C.곱(g[i], C.시그모이드(y)), u[i])
    확인("계약 4.12 — GeGLU 대 계약 문장의 차례(스칼라)", 다른칸(C.겔루(g, u), 문장) == 0)
    gg = (r.standard_normal(200000) * 3).astype(f32)
    gd = gg.astype(np.float64)
    참 = 0.5 * gd * (1 + np.tanh(np.sqrt(2 / np.pi) * (gd + 0.044715 * gd ** 3)))
    오차 = np.abs(C.겔루(gg, np.ones_like(gg)) - 참) / np.maximum(np.abs(참), 2.0 ** -20)
    확인("계약 4.12 — GELU(tanh 근사)의 상대오차 < 32 · 2⁻²⁴", 오차.max() < 32 * 2.0 ** -24, f"최대 {오차.max():.2e}")
    z = np.concatenate([r.standard_normal(4000) * 20, [0.0, -0.0, 1e-20, 300.0, -300.0, 1e30]]).astype(f32)
    문장 = np.empty(len(z), f32)
    for i in range(len(z)):
        문장[i] = C.fma32(f32(60), C.시그모이드(C.곱(z[i], f32(2.0 / 30.0))), f32(-30))
    확인("계약 4.12 — 소프트캡 대 계약 문장의 차례(스칼라)", 다른칸(C.소프트캡(z, 30.0), 문장) == 0)
    zz = (r.standard_normal(200000) * 20).astype(f32)
    오차 = np.abs(C.소프트캡(zz, 30.0) - 30 * np.tanh(zz.astype(np.float64) / 30))
    확인("계약 4.12 — 소프트캡의 절대오차 < 16 · 2⁻²⁴ · 30", 오차.max() < 16 * 2.0 ** -24 * 30, f"최대 {오차.max():.2e}")
    n, hd, W = 1150, 64, 130
    q, k, v = (r.standard_normal((n, hd)).astype(f32) for _ in range(3))
    확인("계약 4.12 — 창이 길이 이상이면 창 없음과 같은 비트", 다른칸(C.어텐션(q, k, v, 창=n), C.어텐션(q, k, v)) == 0)
    a = C.어텐션(q, k, v, 창=W)
    k2, v2 = k.copy(), v.copy()
    R = 1100
    k2[:R - W + 1] = r.standard_normal((R - W + 1, hd))
    v2[:R - W + 1] = r.standard_normal((R - W + 1, hd))
    확인("계약 4.12 — 창 밖의 키 · 값을 바꿔도 행의 출력은 같은 비트", 다른칸(C.어텐션(q, k2, v2, 창=W)[R], a[R]) == 0)
    (Dq, Eq), (Dk, Ek), (Dv, Ev) = C.어텐션자리로(q, "q"), C.어텐션자리로(k, "k"), C.어텐션자리로(v, "v")
    nq, nk, nv = (D[1] * 256 + D[0] for D in (Dq, Dk, Dv))
    Pq, Pk, Pv = C.거듭제곱(Eq), C.거듭제곱(Ek), C.거듭제곱(Ev)
    같음 = True
    for R in (0, 63, 64, 129, 130, 200, 1023, 1024, 1100, 1149):
        M = None
        for g0 in range(0, n, 1024):                                 # 계약 문장: 묶음 차례, 묶음 안은 조각 차례 — 보는 키가 있는 것만
            Mg = None
            for 시작 in range(g0, min(g0 + 1024, n), 64):
                보는 = [j for j in range(시작, min(시작 + 64, n)) if j <= R and R - j < W]
                if not 보는:
                    continue
                m, l, o = C._조각몫(nq, nk, nv, Pq, Pk, Pv, np.array([R]), 시작, n, None, W)
                Mg = (m, l, o) if Mg is None else C._접기(*Mg, m, l, o)
            if Mg is None:
                continue
            M = Mg if M is None else C._접기(*M, *Mg)
        같음 &= 다른칸(C.나눔(M[2], M[1][:, None])[0], a[R]) == 0
    확인("계약 4.12 — 슬라이딩 윈도의 행 = 계약 문장대로 따로 접은 것(보는 조각 · 묶음만, 첫 것이 처음 값)", 같음)


def 시험_gemma3(r):
    """0.24.0 — 계약 4.14(Gemma 3 — 4.12 에서 다른 것): 상수의 비트, 슬라이딩 윈도 층의 규칙(P 가 없음 · 6 · 0 · 배열), 선형 스케일링 8 의 RoPE
    표 = 위치를 8 로 나눈 표(위치 8k 의 값이 스케일링 없는 표의 위치 k 와 같은 비트), 점수 스케일 1/16 의 어텐션 = q 에 1/16 을 곱하고 스케일 1 로
    계산한 어텐션(llama.cpp 의 식 — 2 의 거듭제곱이라 같은 비트)."""
    확인("계약 4.14 — 상수 fp32(1/√256) · √2560 · √3840 의 비트",
         int(C.점수눈금(256).view(np.int32)) == 0x3D800000 and int(C.제곱근(f32(2560)).view(np.int32)) == 0x424A62C2 and
         int(C.제곱근(f32(3840)).view(np.int32)) == 0x4277DEF6)
    # 27B(층 62 개): 점수 스케일은 fp32(1/√(너비 ÷ 헤드 수)) = fp32(1/√168) — llama.cpp 의 1.0f / sqrtf(168.0f) 와 같은 비트여야 한다
    확인("계약 4.14 — 27B 의 점수 스케일 fp32(1/√168) 의 비트(= fp32 의 1 / √168 — llama.cpp 의 식), 헤드 128 의 것과 다르다",
         int(C.점수눈금(5376 // 32).view(np.int32)) == 0x3D9E01B3 and
         int((f32(1.0) / np.sqrt(f32(168.0))).view(np.int32)) == 0x3D9E01B3 and int(C.점수눈금(128).view(np.int32)) == 0x3DB504F3)
    n8, h8 = 70, 128
    q8, k8, v8 = (r.standard_normal((n8, h8)).astype(f32) for _ in range(3))
    w8 = (1.0 + 0.1 * r.standard_normal(h8)).astype(f32)
    확인("계약 4.14 — 헤드 128 의 q · k 정규화 = 4.6 의 정규화(행 하나씩 RMSNorm 을 D = 128 로)",
         다른칸(C.머리정규화(np.concatenate([q8, k8], 1), w8, 1e-6, h8),
              np.concatenate([C.rms정규화(q8, w8, 1e-6), C.rms정규화(k8, w8, 1e-6)], 1)) == 0)

    def 전체(규칙, L):
        return [l for l, w in enumerate(GM.윈도층들(규칙, L)) if not w]
    확인("계약 4.14 — 슬라이딩 윈도 층: P 가 없으면 6(층 5 · 11 · … 이 전체 어텐션 층), 0 이면 모두 윈도 층, 배열이면 그대로",
         전체(None, 34) == [5, 11, 17, 23, 29] and 전체(6, 48) == list(range(5, 48, 6)) and 전체(0, 7) == [] and 전체(4, 9) == [3, 7] and
         GM.윈도층들([True, False, True], 3) == [True, False, True])
    cos8, sin8 = C.rope표(1024, 1e6, hd=256, 인자=np.full(128, 8.0, f32))
    cos1, sin1 = C.rope표(128, 1e6, hd=256)
    확인("계약 4.14 — 선형 스케일링 8 의 RoPE 표: 위치 8k 의 값 = 스케일링 없는 표의 위치 k(같은 비트)",
         다른칸(cos8[::8], cos1) == 0 and 다른칸(sin8[::8], sin1) == 0 and 다른칸(sin8[1::8], sin1) > 0)
    n, hd = 300, 256
    q, k, v = (r.standard_normal((n, hd)).astype(f32) for _ in range(3))
    a = C.어텐션(q, k, v, 눈금=C.점수눈금(hd), 창=130)
    확인("계약 4.14 — 점수 스케일 1/16 = q 에 1/16 을 곱한 스케일 1 의 어텐션(같은 비트)",
         다른칸(a, C.어텐션(C.곱(q, f32(0.0625)), k, v, 눈금=1.0, 창=130)) == 0 and 다른칸(a, C.어텐션(q, k, v, 눈금=1.0, 창=130)) > 0)


def 시험_gemma2():
    """Gemma 2 — 배율을 적용한 점수에 캡 50, 가림은 그 뒤. 두 번째 키 조각을 행별로 읽어도 같은 비트."""
    from types import SimpleNamespace
    import 참조gemma4 as G
    for L, D, F, H, hd, 눈금 in ((26, 2304, 9216, 8, 256, 1/16), (42, 3584, 14336, 16, 256, 1/16),
                                (46, 4608, 36864, 32, 128, 1/12)):
        m = {"block_count": L, "embedding_length": D, "feed_forward_length": F, "attention.head_count": H,
             "attention.head_count_kv": H // 2, "attention.key_length": hd, "attention.value_length": hd,
             "attention.layer_norm_rms_epsilon": 1e-6, "attention.sliding_window": 4096, "context_length": 8192,
             "attn_logit_softcapping": 50., "final_logit_softcapping": 30.}
        g = SimpleNamespace(meta={"general.architecture": "gemma2", **{"gemma2." + k: v for k, v in m.items()}},
                            tensors={f"blk.{l}.attn_v.weight": None for l in range(L)})
        g.tensors["token_embd.weight"] = (14, (D, 256000), 0)
        s = G.설정(g)
        확인(f"Gemma 2 {L}층 — 주기 2, 배율, 캡, Q · K · V 정규화 없음",
             s["윈도층"] == [True, False] * (L // 2) and s["눈금"] == f32(눈금) and s["점수캡"] == 50.0 and
             s["캡"] == 30.0 and not s["qk정규화"] and not s["v정규화"])
        for k, v in (("attention.sliding_window_pattern", 6), ("attn_logit_softcapping", 30.), ("final_logit_softcapping", 0.),
                     ("rope.scaling.factor", 8.), ("attention.value_length", 64), ("attention.value_length_swa", 64)):
            g.meta["gemma2." + k] = v
            try:
                G.설정(g)
            except AssertionError:
                pass
            else:
                확인(f"Gemma 2 — 잘못된 {k} 거부", False)
            if k in m:
                g.meta["gemma2." + k] = m[k]
            else:
                del g.meta["gemma2." + k]
        for t in ("output.weight", f"blk.{L - 1}.attn_k_norm.weight"):
            g.tensors[t] = (14, (D, 256000), 0)
            try:
                G.설정(g)
            except AssertionError:
                pass
            else:
                확인(f"Gemma 2 — 추가된 {t} 거부", False)
            del g.tensors[t]
    # 블록의 정수 곱 32 × 8 × 8, 눈금 1/16. 두 번째 키의 큰 점수가 첫 행의 최댓값에 섞여서는 안 된다.
    n = np.full((2, 256), 8, np.int64)
    n[:, 32:] = 0
    k = n.copy()
    k[1] *= 2
    P = np.ones((2, 8), f32)
    m, _, _ = C._조각몫(n, k, n, P, P, P, np.arange(2), 0, 2, 점수캡=50.)
    확인("Gemma 2 — 점수 128 · 256 에 캡 50 을 씌운 뒤 가림과 최댓값",
         다른칸(m, C.소프트캡(np.array([128., 256.], f32), 50.)) == 0)
    r = np.random.default_rng(502)
    for hd, 눈금 in ((128, f32(1/12)), (256, f32(1/16))):
        q, k, v = ((r.standard_normal((69, hd)) * 5).astype(f32) for _ in range(3))
        for 창 in (None, 5):
            a = C.어텐션(q, k, v, 눈금=눈금, 창=창, 점수캡=50.)
            b = C.어텐션(q, k, v, 눈금=눈금, 창=창, 점수캡=50., 첫행=64)
            c = C.어텐션(q, k, v, 눈금=눈금, 창=창)
            확인(f"Gemma 2 — 헤드 {hd} 창 {창} 점수 캡과 조각 경계", 다른칸(a[64:], b) == 0 and 다른칸(a, c) > 0)


def 시험_gemma4e(r):
    """0.24.0 의 24-5 — 계약 4.12 의 7 ~ 9(Gemma 4 E2B · E4B): 상수의 비트(llama.cpp 의 fp32 식과 같은 값), 층마다의 입력(PLE) 대 계약 문장을
    그대로 옮긴 차례(층 하나씩 RMSNorm 을 D = n 으로 · 곱 하나 · 더하기 하나), 계약의 식(M e₀ 에 eps) = llama.cpp 의 접은 식(M x₀ 에
    eps · 너비)(배정밀도), KV 공유 층이 보는 층."""
    두 = f32(2.0)
    확인("계약 4.12 의 9 — 상수 c_h = fp32(√½) · c_p(n 256) = 제곱근(fp32(128)) · √1536 의 비트, llama.cpp 의 fp32 식과 같다",
         int(C.층입력c_h.view(np.int32)) == 0x3F3504F3 and int((f32(1.0) / np.sqrt(두)).view(np.int32)) == 0x3F3504F3 and
         int(C.층입력스케일(256).view(np.int32)) == 0x413504F3 and int((np.sqrt(f32(256.0)) / np.sqrt(두)).view(np.int32)) == 0x413504F3 and
         int(C.제곱근(f32(1536)).view(np.int32)) == 0x421CC471)
    T, L, n = 6, 3, 256
    e = (r.standard_normal((T, L * n)) * 10.0 ** r.uniform(-2, 1, (T, 1))).astype(f32)
    u = (r.standard_normal((T, L * n)) * 10.0 ** r.uniform(-3, 2, (T, 1))).astype(f32)
    w = (1.0 + 0.2 * r.standard_normal(n)).astype(f32)
    w1 = C.곱(w, C.층입력c_h)
    문장 = np.concatenate([C.더(C.rms정규화(u[:, l * n:(l + 1) * n], w1, 1e-6), C.곱(e[:, l * n:(l + 1) * n], C.층입력스케일(n)))
                         for l in range(L)], 1)
    확인("계약 4.12 의 9 — 층마다의 입력 대 계약 문장의 차례(층 하나씩 RMSNorm 을 D = n 으로, e · c_p 를 더함)", 다른칸(C.층입력(e, u, w, n), 문장) == 0)
    D, eps = 1536, 1e-6                                              # llama.cpp: 가중치 없는 RMSNorm 을 M x₀(= √D · M e₀)에 eps · D 로
    m = u.astype(np.float64).reshape(T, L, n)
    계약식 = m / np.sqrt((m * m).mean(-1, keepdims=True) + eps)
    라마식 = (m * math.sqrt(D)) / np.sqrt((m * m * D).mean(-1, keepdims=True) + eps * D)
    차 = float(np.abs(계약식 - 라마식).max() / np.abs(계약식).max())
    확인("계약 4.12 의 9 — 계약의 식 = llama.cpp 의 접은 식(배정밀도 — 상대 차 < 10⁻¹²)", 차 < 1e-12, f"최대 {차:.1e}")
    # KV 공유: E2B(35 층 · 뒤 20 층 공유 · 전체 어텐션 층 4 · 9 · …) · E4B(42 층 · 뒤 18 층 · 전체 어텐션 층 5 · 11 · …)
    e2 = [l % 5 != 4 for l in range(35)]
    e4 = [l % 6 != 5 for l in range(42)]
    원2 = [GM.KV원층(l, 15, e2[l]) for l in range(35)]
    원4 = [GM.KV원층(l, 24, e4[l]) for l in range(42)]
    확인("계약 4.12 의 8 — KV 공유 층이 보는 층: 자기 KV 가 있는 층은 자기, 그 뒤는 슬라이딩 윈도 층 L₀ − 2 · 전체 어텐션 층 L₀ − 1",
         원2[:15] == list(range(15)) and all(원2[l] == (13 if e2[l] else 14) for l in range(15, 35)) and e2[13] and not e2[14] and
         원4[:24] == list(range(24)) and all(원4[l] == (22 if e4[l] else 23) for l in range(24, 42)) and e4[22] and not e4[23] and
         원2[19] == 14 and 원2[15] == 13 and 원4[29] == 23 and 원4[24] == 22)


def 시험_gemma4moe(r):
    """0.24.0 의 24-5 — 계약 4.12 의 10(Gemma 4 26B-A4B 의 MoE): 상수 c_r(너비 2,816)의 비트 — llama.cpp 의 fp32 식 1.0f / sqrtf(너비) 와
    같고 1/√너비 의 바른 반올림이다, 라우터 입력의 가중치 w′ = s · c_r 과 무게의 전문가 배율 w · s_e 대 계약 문장을 그대로 옮긴 차례(곱
    하나씩), 한 행의 무게는 다른 행과 상관없다."""
    D = 2816
    c = C.라우터배율(D)
    decimal.getcontext().prec = 60
    참 = decimal.Decimal(1) / decimal.Decimal(D).sqrt()
    반ulp = (decimal.Decimal(float(np.nextafter(c, f32(1)))) - decimal.Decimal(float(c))) / 2
    확인("계약 4.12 의 10 — 상수 c_r = 1 ÷ 제곱근(fp32(2,816)) = 0x3C9A5FB2, llama.cpp 의 fp32 식과 같고 1/√2,816 의 바른 반올림",
         int(c.view(np.int32)) == 0x3C9A5FB2 and int((f32(1.0) / np.sqrt(f32(D))).view(np.int32)) == 0x3C9A5FB2 and
         abs(decimal.Decimal(float(c)) - 참) <= 반ulp)
    s = (r.standard_normal(D) * 10.0 ** r.uniform(-1, 1, D)).astype(f32)
    w1 = C.라우터가중(s, D)
    확인("계약 4.12 의 10 — 라우터 입력의 가중치 w′_c = s_c · c_r 대 계약 문장(칸마다 곱 하나)",
         다른칸(w1, np.array([C.곱(s[i], c) for i in range(D)], f32)) == 0)
    T, E, k = 9, 128, 8
    lg = (r.standard_normal((T, E)) * 3).astype(f32)
    고른 = C.상위k(lg, k)
    w = C.전문가무게(C.소프트맥스전문가(lg), 고른)
    se = (r.uniform(0.2, 3.0, E)).astype(f32)
    w2 = C.전문가배율(w, se, 고른)
    문장 = np.array([[C.곱(w[t, j], se[고른[t, j]]) for j in range(k)] for t in range(T)], f32)
    확인("계약 4.12 의 10 — 무게의 전문가 배율 w_r · s_(e_r) 대 계약 문장(곱 하나), 한 행의 무게는 다른 행과 상관없다",
         다른칸(w2, 문장) == 0 and 다른칸(C.전문가배율(w[[5, 2]], se, 고른[[5, 2]]), w2[[5, 2]]) == 0)


def 시험_deepseek2(r):
    """0.24.0 24-2 — 계약 4.13(deepseek2)과 1 절의 Q5_0: 상수의 비트, Q5_0 풀기 대 llama.cpp 의 식을 칸 하나씩, NORM RoPE 대 계약 문장(스칼라)과
    차원을 바꾼 NeoX 식, 시그모이드 라우팅 대 계약 문장(스칼라 — 같은 점수는 작은 번호 먼저), 값의 폭이 키와 다른 어텐션 = 값을 키 전체로
    둔 어텐션의 앞 열(그룹 둘)."""
    확인("계약 4.13 — 상수 fp32(1/√192) · 1/16 · β 둘의 비트",
         int(f32(1.0 / np.sqrt(np.float64(192))).view(np.int32)) == 0x3D93CD3A and f32(1.0 / np.sqrt(np.float64(256))) == f32(0.0625) and
         int(f32(1.7999999523162842).view(np.int32)) == 0x3FE66666 and int(f32(2.447999954223633).view(np.int32)) == 0x401CAC08)
    N, K = 5, 96
    raw = r.integers(0, 256, (N, K // 32, 22), dtype=np.uint8)
    d16 = (r.standard_normal((N, K // 32)) * 0.01).astype(np.float16)
    raw[:, :, :2] = d16.view(np.uint8).reshape(N, K // 32, 2)
    q, d = C.풀기Q5_0(raw.reshape(-1), N, K)
    같음 = True
    for n in range(N):
        for b in range(K // 32):
            bl = raw[n, b]
            qh = int.from_bytes(bytes(bl[2:6]), "little")
            for j in range(16):                                        # llama.cpp 의 dequantize_row_q5_0 그대로
                x0 = ((int(bl[6 + j]) & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16
                x1 = ((int(bl[6 + j]) >> 4) | ((qh >> (j + 12)) & 0x10)) - 16
                같음 &= int(q[n, 32 * b + j]) == x0 and int(q[n, 32 * b + j + 16]) == x1
            같음 &= bool(d[n, b] == f32(d16[n, b]))
    확인("Q5_0 — 풀기 대 llama.cpp 의 dequantize_row_q5_0(칸 하나씩)", 같음)
    Rr = 64
    cos, sin = C.rope표(64, 1e6, hd=Rr)
    위치 = np.array([0, 1, 2, 5, 17, 30, 31, 40, 63])
    x = (r.standard_normal((len(위치), Rr)) * 3).astype(f32)
    y = C.rope이웃(x, cos, sin, 위치)
    문장 = np.empty_like(y)
    for t in range(len(위치)):
        for i in range(Rr // 2):
            c_, s_ = cos[위치[t], i], sin[위치[t], i]
            문장[t, 2 * i] = C.fma32(x[t, 2 * i], c_, -C.곱(x[t, 2 * i + 1], s_))
            문장[t, 2 * i + 1] = C.fma32(x[t, 2 * i + 1], c_, C.곱(x[t, 2 * i], s_))
    짝 = np.concatenate([np.arange(0, Rr, 2), np.arange(1, Rr, 2)])        # 이웃 짝 (2i, 2i + 1) → 반쪽 짝 (i, i + R/2)
    neox = np.empty_like(y)
    neox[:, 짝] = C.rope(np.ascontiguousarray(x[:, 짝]), cos, sin, 위치)
    확인("계약 4.13 3 — NORM RoPE 대 계약 문장(스칼라) · 차원을 바꾼 NeoX 식", 다른칸(y, 문장) == 0 and 다른칸(y, neox) == 0)
    T, E, k, β = 6, 64, 4, 1.7999999523162842
    l = (r.standard_normal((T, E)) * 2).astype(f32)
    b = (r.standard_normal(E) * 0.01).astype(f32)
    l[1, 3] = l[1, 7] = f32(5.0)                                       # 같은 점수 둘(상위 k 안)
    b[7] = b[3]
    고른, w = C.시그모이드전문가(l, b, k, True, β)
    같음 = True
    for t in range(T):
        p = [C.시그모이드(l[t, e]) for e in range(E)]
        s = [C.더(p[e], b[e]) for e in range(E)]
        순 = sorted(range(E), key=lambda e: (-float(s[e]), e))[:k]
        합 = p[순[0]]
        for e in 순[1:]:
            합 = C.더(합, p[e])
        ww = np.array([C.곱(C.나눔(p[e], max(합, f32(2.0 ** -14))), f32(β)) for e in 순], f32)
        같음 &= 고른[t].tolist() == 순 and 다른칸(w[t], ww) == 0
    줄1 = 고른[1].tolist()
    확인("계약 4.13 8 — 시그모이드 라우팅 대 계약 문장(스칼라 — 같은 점수는 작은 번호 먼저)",
         같음 and 3 in 줄1 and 7 in 줄1 and 줄1.index(3) + 1 == 줄1.index(7), str(줄1))
    n, Dk, Dv = 1100, 96, 64
    q, kk = (r.standard_normal((n, Dk)).astype(f32) for _ in range(2))
    전체 = C.어텐션(q, kk, kk, 눈금=f32(0.0625))
    앞 = C.어텐션(q, kk, np.ascontiguousarray(kk[:, :Dv]), 눈금=f32(0.0625))
    확인("계약 4.13 6 — 값의 폭이 키와 다른 어텐션 = 값을 키 전체로 둔 어텐션의 앞 열(그룹 둘)", 다른칸(앞, 전체[:, :Dv]) == 0)


def _J곱한칸(J행, x행):
    """계약 5.4 의 2 를 칸 하나씩 — 파이썬 실수(배정밀도)로 s ← s + J · x 를 j 차례로(규칙 R 의 입력 읽기), 끝은 정확한 유리수에서 규칙 R."""
    s = 0.0
    for j in range(len(x행)):
        xv = float(x행[j])
        if 0 < abs(xv) < 2.0 ** -126:
            xv = math.copysign(0.0, xv)
        s = s + float(J행[j]) * xv
    return 반올림R(Fraction(s), 영음수=math.copysign(1.0, s) < 0)


def 시험_J곱(r):
    D, Dp, R = 96, 12, 7
    J = (r.standard_normal((Dp, D)) * 2.0 ** r.integers(-12, 8, (Dp, D))).astype(np.float16)
    J[0, :6] = np.float16(2.0 ** -24)                             # 반실수의 비정규수
    J[1, :4] = np.float16(-0.0)
    J[2, :5] = np.float16(65504.0)
    J[3, :] = 0
    J[3, :3] = 1                                                    # 차례가 값을 바꾸는 상쇄: (2⁶⁰ + 1) − 2⁶⁰ = 0(정확한 합은 1)
    J[4, :] = 0
    J[4, 0], J[4, 1] = np.float16(2.0 ** -14), np.float16(2.0 ** -24)  # 2⁻¹²⁶ 문턱 둘레
    x = 활성값(r, R, D)
    x[5, :3] = [2.0 ** 60, 1.0, -(2.0 ** 60)]
    x[6, :2] = [-(2.0 ** -112), 2.0 ** -126]                          # s = −(2⁻¹²⁶ − 2⁻¹⁵⁰) → 부호를 지킨 0(−0)
    x[4, :2] = [2.0 ** -112, 2.0 ** -126]                             # s = 2⁻¹²⁶ + 2⁻¹⁵⁰ → 2⁻¹²⁶(같으면 짝수)
    x[2, 5] = np.float32(1e-40)                                     # 짧은실수의 비정규수 입력 → 0 으로 읽는다
    got = C.J곱(J, x)
    want = np.array([[_J곱한칸(J[i], x[q]) for i in range(Dp)] for q in range(R)], f32)
    d = 다른칸(got, want)
    확인("Jacobian lens — J곱 대 계약 문장(칸 하나씩)", d == 0, f"{got.size} 개 중 다른 칸 {d}")
    확인("Jacobian lens — 상쇄의 차례 · 문턱", got[5, 3] == 0 and got[6, 4] == 0 and np.signbit(got[6, 4]) and got[4, 4] == f32(2.0 ** -126),
       f"{got[5, 3]!r} · {got[6, 4]!r} · {got[4, 4]!r}")
    d = 다른칸(np.concatenate([C.J곱(J, x[q:q + 1]) for q in range(R)], 0), got)
    확인("Jacobian lens — 행 하나씩 = 한 번에", d == 0, f"다른 칸 {d}")
    x = 활성값(r, R, D)                                              # +0 인 블록이 있다(−0 은 +0 이 된다 — s 가 +0 에서 시작)
    d = 다른칸(C.J곱(np.eye(D, dtype=np.float16), x), x)
    확인("Jacobian lens — J = 단위행렬이면 u = x", d == 0, f"다른 칸 {d}")


def 시험_J파일(r):
    J = {l: (r.standard_normal((8, 8)) * 4).astype(np.float16) for l in (0, 3, 5)}
    with tempfile.TemporaryDirectory() as 곳:
        p = os.path.join(곳, "t.jlens.safetensors")
        JL.쓰기(p, J, 7, {"fit": json.dumps({"tool": "시험"})})
        J2, m = JL.읽기(p)
        같음 = sorted(J2) == [0, 3, 5] and all(np.array_equal(J2[l].view(np.uint16), J[l].view(np.uint16)) for l in J)
        확인("J 파일 — 쓰기 · 읽기", 같음 and m["format"] == JL.형식 and m["d_model"] == "8" and m["n_layers"] == "7" and
           json.loads(m["fit"])["tool"] == "시험")

        def 손(머리, 자료, 이름):                                    # 명세(safetensors)대로 손으로 만든 파일
            h = json.dumps(머리).encode("utf-8")
            h += b" " * (-len(h) % 8)
            q = os.path.join(곳, 이름)
            open(q, "wb").write(struct.pack("<Q", len(h)) + h + 자료)
            return q
        메 = {"format": "geulpu-jlens/1", "d_model": "2", "n_layers": "3"}
        값 = np.array([[1, -2], [0.5, 65504]], np.float16)
        J3, _ = JL.읽기(손({"__metadata__": 메, "J.1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}, 값.tobytes(), "손.st"))
        확인("J 파일 — 손으로 만든 safetensors", sorted(J3) == [1] and np.array_equal(J3[1].view(np.uint16), 값.view(np.uint16)))
        틀림들 = {"끝 층(L − 1)": ({"__metadata__": 메, "J.2": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}, 값.tobytes()),
                "F32": ({"__metadata__": 메, "J.1": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}, 값.astype(np.float32).tobytes()),
                "빈틈": ({"__metadata__": 메, "J.1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]}}, bytes(8) + 값.tobytes()),
                "남는 바이트": ({"__metadata__": 메, "J.1": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]}}, 값.tobytes() + bytes(8)),
                "format 없음": ({"__metadata__": {"d_model": "2", "n_layers": "3"}, "J.1": {"dtype": "F16", "shape": [2, 2],
                                                                                      "data_offsets": [0, 8]}}, 값.tobytes())}
        못 = []
        for 이름, (머리, 자료) in 틀림들.items():
            try:
                JL.읽기(손(머리, 자료, "틀림.st"))
                못.append(이름)
            except ValueError:
                pass
        확인("J 파일 — 틀린 파일의 거절", not 못, f"받아 버린 것 {못}" if 못 else f"{len(틀림들)} 가지")


def 시험_inkling2(r):
    """0.25.0 25-1 — 계약 4.15(Inkling 2): 상수의 비트, 로그 · τ 대 정확한 값(decimal)과 계약 문장, L2 클리핑 · 상대 위치 편향 표 · 짧은 합성곱
    (정적 · 동적) · 블록 어텐션 잔차 · 반복 제어 · SITU 대 계약 문장을 칸 하나씩 옮긴 스칼라 계산(비트), 어텐션의 편향 · 싱크 — 넣지 않으면
    앞의 계약 그대로, 아주 작은 싱크는 싱크 없는 것과 비트가 같다, fp64 와의 차이."""
    decimal.getcontext().prec = 60
    # 상수 — 1 ÷ 제곱근(fp32(n)) 은 1/√n 의 바른 반올림(n = 5 · 9 · 2,304)
    좋음 = True
    for n in (5, 9, 2304):
        c = C.역제곱근상수(n)
        참 = decimal.Decimal(1) / decimal.Decimal(n).sqrt()
        반ulp = (decimal.Decimal(float(np.nextafter(c, f32(1)))) - decimal.Decimal(float(c))) / 2
        좋음 &= abs(decimal.Decimal(float(c)) - 참) <= 반ulp
    확인("계약 4.15 — 상수 1 ÷ 제곱근(fp32(n)) 은 n = 5 · 9 · 2,304 에서 1/√n 의 바른 반올림", 좋음)
    # 로그 — 문장(스칼라)과 비트, 정확한 ln 과 2 ulp 안, ln 1 = 0
    x = np.concatenate([[1.0, np.nextafter(f32(1), f32(2)), 1.5, 2.0, 1.99999988, 128.0], r.uniform(1, 200, 300)]).astype(f32)
    y = C.로그(x)
    문장 = []
    for v in x:
        m, e = math.frexp(float(v))
        k = f32(e - 1)
        L = C.로그1p(C.빼기(f32(m * 2), f32(1)))
        문장.append(C.fma32(k, C._L["ln2_hi"], C.fma32(k, C._L["ln2_lo"], L)))
    ulp = max(abs(decimal.Decimal(float(a)) - decimal.Decimal(float(v)).ln()) /
              (decimal.Decimal(float(np.nextafter(a, f32(1e9)))) - decimal.Decimal(float(a))) for a, v in zip(y[1:], x[1:]))
    확인("계약 4.15 — 로그(x ≥ 1) 대 계약 문장(칸마다), 정확한 ln 과의 차이 2 ulp 안, 로그(1) = 0",
         다른칸(y, np.array(문장, f32)) == 0 and ulp <= 2 and float(y[0]) == 0.0, f"최대 {float(ulp):.2f} ulp")
    # τ — 바닥 안은 정확히 1, 그 밖은 곱해더하기(α, 로그(u), 1)
    위치 = np.array([0, 1, 8190, 8191, 8192, 12345, 100000, 1048575])
    τ = C.로그스케일(위치, 8192, 0.1)
    문장 = [f32(1) if (p + 1) / 8192 <= 1 else C.fma32(f32(0.1), C.로그(np.array([C.나눔(f32(p + 1), f32(8192))], f32))[0], f32(1)) for p in 위치]
    확인("계약 4.15 — τ(위치) 대 계약 문장(위치마다), 바닥 안(위치 + 1 ≤ 8,192)은 정확히 1",
         다른칸(τ, np.array(문장, f32)) == 0 and (τ[:4] == 1).all())
    # L2 클립 — 가닥 · 접기의 합, 노름 + 10⁻⁶, min(1, c/d), 곱 하나
    hd, H = 128, 3
    q = (r.standard_normal((4, H * hd)) * r.uniform(0.01, 4, (4, 1))).astype(f32)
    y = C.L2클립(q, 22.627416997969522, hd)
    문장 = np.empty_like(q)
    for i in range(4):
        for h in range(H):
            v = q[i, h * hd:(h + 1) * hd]
            p = [C.곱(v[t], v[t]) if t < hd else f32(0) for t in range(256)]
            접기 = 128
            while 접기:
                p = [C.더(p[t], p[t + 접기]) for t in range(접기)] + p[접기:]
                접기 //= 2
            f = min(C.나눔(f32(22.627416997969522), C.더(C.제곱근(p[0]), f32(1e-6))), f32(1))
            문장[i, h * hd:(h + 1) * hd] = [C.곱(v[t], f) for t in range(hd)]
    작은 = (q * f32(1e-3)).astype(f32)
    확인("계약 4.15 — L2 노름 클리핑 대 계약 문장(헤드마다), 노름이 문턱보다 작은 헤드는 그대로",
         다른칸(y, 문장) == 0 and 다른칸(C.L2클립(작은, 22.627416997969522, hd), 작은) == 0)
    # 상대 위치 편향 표 — r₀ · W(곱) 그다음 k 차례의 곱해더하기
    rr = r.standard_normal((3, 2, 16)).astype(f32)
    W = r.standard_normal((40, 16)).astype(f32)
    표 = C.상대편향표(rr, W)
    문장 = np.empty(표.shape, f32)
    for t in range(3):
        for h in range(2):
            for d in range(40):
                b = C.곱(rr[t, h, 0], W[d, 0])
                for kk in range(1, 16):
                    b = C.fma32(rr[t, h, kk], W[d, kk], b)
                문장[t, h, d] = b
    확인("계약 4.15 — 상대 위치 편향 표 대 계약 문장(행 · 헤드 · 거리마다)", 다른칸(표, 문장) == 0)
    # 짧은 합성곱 — 정적 · 동적(탭마다 w + a 의 더하기 하나), 체인, (y + s) · c, 상태 이어 쓰기
    T, Cn, Hk = 6, 64, 2
    yy = r.standard_normal((T, Cn)).astype(f32)
    w = r.standard_normal((Cn, 4)).astype(f32)
    a = r.standard_normal((T, Hk * 4)).astype(f32)
    좋음 = True
    for 동적 in (None, a):
        o, 상태 = C.짧은합성곱(yy, w, None, 동적, Hk)
        yp = np.concatenate([np.zeros((3, Cn), f32), yy])
        c = C.역제곱근상수(9 if 동적 is not None else 5)
        for t in range(T):
            for ch in range(Cn):
                ww = [w[ch, j] if 동적 is None else C.더(w[ch, j], a[t, (ch // (Cn // Hk)) * 4 + 3 - j]) for j in range(4)]
                s = C.곱(ww[0], yp[t, ch])
                for j in range(1, 4):
                    s = C.fma32(ww[j], yp[t + j, ch], s)
                좋음 &= int(np.asarray(C.곱(C.더(yy[t, ch], s), c), f32).view(np.int32)) == int(o[t, ch:ch + 1].view(np.int32)[0])
        앞, s1 = C.짧은합성곱(yy[:4], w, None, None if 동적 is None else 동적[:4], Hk)
        뒤, _ = C.짧은합성곱(yy[4:], w, s1, None if 동적 is None else 동적[4:], Hk)
        좋음 &= 다른칸(np.concatenate([앞, 뒤]), o) == 0
    확인("계약 4.15 — 짧은 합성곱(정적 · 동적 탭) 대 계약 문장(칸마다), 두 번에 나눠 상태를 이어 쓰면 한 번과 같다", 좋음)
    # 블록 어텐션 잔차 — 상태 하나면 RMSNorm0(x) 그대로, 셋이면 계약 문장(행 · 질의마다)
    D = 64
    상태들 = [(r.standard_normal((3, D)) * 2).astype(f32) for _ in range(2)]
    x = (r.standard_normal((3, D)) * 2).astype(f32)
    Qm = r.standard_normal((2, D)).astype(f32)
    Qn, QE = C.가중치16(Qm)
    o = C.블록섞기(상태들, x, Qn, QE)
    한 = np.ones(D, f32)
    Sh = [C.rms정규화(s, 한, 1e-6) for s in 상태들 + [x]]
    z = [C.곱(C.행렬곱16(s, Qn, QE, np.zeros(2, f32)), C.역제곱근상수(D)) for s in Sh]
    문장 = np.empty(o.shape, f32)
    for t in range(3):
        for j in range(2):
            zs = [z[s][t, j] for s in range(3)]
            m = max(zs)
            e = [C.적힌지수(np.array([C.빼기(v, m)], f32))[0] for v in zs]
            합 = C.더(C.더(e[0], e[1]), e[2])
            p = [C.나눔(v, 합) for v in e]
            v = C.곱(p[0], Sh[0][t])
            for s in (1, 2):
                v = C.fma32(np.full(D, p[s], f32), Sh[s][t], v)
            문장[t, j] = v
    확인("계약 4.15 — 블록 어텐션 잔차 대 계약 문장(행 · 질의마다), 상태가 x 하나면 RMSNorm0(x) 그대로",
         다른칸(o, 문장) == 0 and 다른칸(C.블록섞기([], x, Qn, QE)[:, 0], C.rms정규화(x, 한, 1e-6)) == 0)
    # 반복 제어 · SITU · tanh
    c_, m_ = (r.standard_normal((3, D)).astype(f32) for _ in range(2))
    아래, 이득, 잊기 = (C.가중치16(r.standard_normal(s).astype(f32) / 8) for s in ((32, 2 * D), (D, 32), (D, 32)))
    out = C.반복제어(c_, m_, 아래, 이득, 잊기)
    aa = C.행렬곱16(np.concatenate([C.rms정규화(c_, 한, 1e-6), C.rms정규화(m_, 한, 1e-6)], 1), 아래[0], 아래[1], np.zeros(32, f32))
    g_ = C.소프트캡(C.행렬곱16(aa, 이득[0], 이득[1], np.zeros(D, f32)), 1.0)
    f_ = C.소프트캡(C.행렬곱16(aa, 잊기[0], 잊기[1], np.zeros(D, f32)), 1.0)
    gg = (r.standard_normal(500) * 5).astype(f32)
    uu = (r.standard_normal(500) * 40).astype(f32)
    tt = (r.standard_normal(2000) * 3).astype(f32)
    확인("계약 4.15 — 반복 제어 = 곱해더하기(g, m, 곱해더하기(−f, c, c)), SITU = (소프트캡(g, β) · σ(g)) · 소프트캡(u, λ), "
         "tanh = 소프트캡(x, 1) 이 fp64 의 tanh 와 2⁻²² 안",
         다른칸(out, C.fma32(g_, m_, C.fma32(-f_, c_, c_))) == 0 and
         다른칸(C.SITU(gg, uu, 4.0, 25.0), C.곱(C.곱(C.소프트캡(gg, 4.0), C.시그모이드(gg)), C.소프트캡(uu, 25.0))) == 0 and
         float(np.max(np.abs(C.탄(tt).astype(np.float64) - np.tanh(tt.astype(np.float64))))) <= 2.0 ** -22)
    # 어텐션의 편향 · 싱크
    n, hd = 140, 128
    q, k, v = (r.standard_normal((n, hd)).astype(f32) for _ in range(3))
    a0 = C.어텐션(q, k, v)
    a1 = C.어텐션(q, k, v, 편향=None, 범위=0, 싱크=None)
    a2 = C.어텐션(q, k, v, 싱크=np.full(n, -1e30, f32))
    표 = r.standard_normal((n, 100)).astype(f32)
    t = r.standard_normal(n).astype(f32)
    a3 = C.어텐션(q, k, v, 창=90, 편향=표, 범위=100, 싱크=t)
    i = np.arange(n)
    dist = i[:, None] - i[None, :]
    sc = (q.astype(np.float64) @ k.astype(np.float64).T) * float(C.점수눈금(hd))
    sc += np.where((dist >= 0) & (dist < 100), 표[i[:, None], np.clip(dist, 0, 99)], 0.0)
    sc = np.where((dist < 0) | (dist >= 90), -np.inf, sc)
    mx = np.maximum(sc.max(1), t.astype(np.float64))
    e = np.exp(sc - mx[:, None])
    참 = (e @ v.astype(np.float64)) / (e.sum(1) + np.exp(t - mx))[:, None]
    차 = float(np.max(np.abs(a3 - 참)))
    확인("계약 4.15 — 어텐션: 편향 · 싱크를 넣지 않으면 앞의 계약 그대로, 아주 작은 싱크(−10³⁰)는 싱크 없는 것과 비트가 같다, 편향 · 싱크 · 창의 "
         "결과가 fp64 와 2⁻⁹ 안", 다른칸(a0, a1) == 0 and 다른칸(a0, a2) == 0 and 차 <= 2.0 ** -9, f"fp64 와 최대 {차:.1e}")


def _바닥지수(q):
    """정확한 유리수 q > 0 → ⌊log₂ q⌋."""
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    return e


def _f32유리(u):
    """fp32 비트(정수) → 정확한 유리수(유한한 값)."""
    return Fraction(struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0])


def _f32비트(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _BF16유리(u):
    """계약 1.4 의 1 을 정확한 유리수로: fp32 비트 u(유한) → bf16 비트 — 그 크기의 bf16 칸(2^(max(e, −126) − 7))으로 가장 가까운 쪽, 같으면 짝수."""
    x = _f32유리(u)
    부호 = (int(u) >> 31) & 1
    if x == 0:
        return 부호 << 15
    a = abs(x)
    밑 = max(_바닥지수(a), -126) - 7
    q = a / Fraction(2) ** 밑
    n = q.numerator // q.denominator
    나머지 = q - n
    if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and n % 2 == 1):
        n += 1
    v = n * Fraction(2) ** 밑
    if v >= Fraction(2) ** 128:
        return (부호 << 15) | 0x7F80
    return (부호 << 15) | (_f32비트(float(v)) >> 16)


def _MMA한번유리(av, bv, c, F, e0, 아래=-126):
    """계약 1.4 의 3 을 항 하나씩 정확한 유리수로: 값 x = s · 2^e (정규수 s ∈ [1, 2), |x| < 2⁻¹²⁶ 이면 e = −126 — F16 피연산자는 2⁻¹⁴ · −14,
    계약 2.3 의 2), 곱의 항은 (s_a · s_b, e_a + e_b), c 의 항은 (s_c, e_c), 0 인 항의 지수는 e0. 가장 큰 지수 em 에 맞춰 항마다
    s · 2^(e − em + F) 를 0 쪽 정수로, 합 · 2^(em − F) 를 fp32 로 0 쪽(비정규수는 2⁻¹⁴⁹ 단위), 0 은 +0."""
    def 맞춤(x, 밑=-126):
        if x == 0:
            return Fraction(0), 밑
        e = max(_바닥지수(abs(x)), 밑)
        return x / Fraction(2) ** e, e
    항 = []
    for a, b in zip(av, bv):
        (sa, ea), (sb, eb) = 맞춤(a, 아래), 맞춤(b, 아래)
        항.append((sa * sb, ea + eb if sa * sb != 0 else e0))
    sc, ec = 맞춤(c)
    항.append((sc, ec if sc != 0 else e0))
    em = max(e for _, e in 항)
    합 = sum(int(s * Fraction(2) ** (e - em + F)) for s, e in 항)            # int() 는 0 쪽으로 자른다
    x = 합 * Fraction(2) ** (em - F)
    if x == 0:
        return f32(0.0)
    a = abs(x)
    밑 = max(_바닥지수(a), -126) - 23
    n = a.numerator * 2 ** max(0, -밑) // (a.denominator * 2 ** max(0, 밑))   # ⌊a / 2^밑⌋
    v = n * Fraction(2) ** 밑
    if v >= Fraction(2) ** 128:
        return f32(np.inf if x > 0 else -np.inf)
    y = f32(float(v) if x > 0 else -float(v))
    return f32(0.0) if y == 0 else y


def _MMA유리(a16, b16, c, 계열, 형식="bf16"):
    L, F, e0 = C.BF16계열[계열]
    if 형식 == "f16":                                                               # 계약 2.3 — F16 피연산자(비정규 지수 −14)
        av = [Fraction(float(np.uint16(u).view(np.float16))) for u in a16]
        bv = [Fraction(float(np.uint16(u).view(np.float16))) for u in b16]
        아래 = -14
    else:
        av = [_f32유리(int(u) << 16) for u in a16]
        bv = [_f32유리(int(u) << 16) for u in b16]
        아래 = -126
    cc = Fraction(float(c))
    for i in range(0, 16, L):
        cc = Fraction(float(_MMA한번유리(av[i:i + L], bv[i:i + L], cc, F, e0, 아래)))
    return f32(float(cc)) if cc != 0 else f32(0.0)


def _bf16무작위(r, 모양, 넓이=40):
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 15
    v = 부호 | ((127 + r.integers(-넓이, 넓이 + 1, n)).astype(np.uint32) << 7) | r.integers(0, 128, n).astype(np.uint32)
    k = r.random(n)
    v = np.where(k < 0.06, 부호, v)                                                  # 0 · −0
    v = np.where((k >= 0.06) & (k < 0.12), 부호 | r.integers(1, 128, n).astype(np.uint32), v)   # 비정규수
    return v.astype(np.uint16).reshape(모양)


def 시험_BF16(r):
    """GeulPUv2 BF16 행렬곱 B1 — 계약 1.4(BF16 텐서 코어, 16비트 가중치의 빠른 모드): BF16로 대 정확한 유리수의 가까운 쪽(같으면 짝수),
    텐서곱합(numpy) 대 계약 문장을 항 하나씩 옮긴 유리수 셈(계열 H · A — 무작위 · 0 · −0 · 비정규수 · 상쇄 · c 가 크거나 작은 것),
    하드웨어 출력(시험/bf16텐서경우.json — H100 · RTX 4070 Ti), 행렬곱BF16 의 열 청크 · 다른 행 · 0 채우기."""
    u = r.integers(0, 0x7F800000, 20000).astype(np.uint32) | (r.integers(0, 2, 20000).astype(np.uint32) << 31)
    u[:200] = (u[:200] & 0xFFFF0000) | 0x8000                                       # 같은 거리(짝수 쪽)
    u[200:260] = r.integers(1, 1 << 23, 60).astype(np.uint32)                       # 비정규수
    u[260:264] = [0x7F7F7FFF, 0x7F7F8000, 0x00000000, 0x80000000]                  # 넘침 둘레 · 0 · −0
    got = C.BF16로(u.view(f32))
    다름 = sum(int(got[i]) != _BF16유리(u[i]) for i in range(len(u)))
    확인("BF16 — BF16로 대 정확한 유리수의 가까운 쪽(같으면 짝수), 20,000 값(같은 거리 · 비정규수 · 넘침 둘레)", 다름 == 0, f"다른 값 {다름}")
    for 계열 in ("H", "A"):
        다름 = 0
        n = 0
        for t in range(6):
            M, N = 4, 6
            A = _bf16무작위(r, (M, 16), 40 if t < 3 else 3)
            B = _bf16무작위(r, (N, 16), 40 if t < 3 else 3)
            if t == 4:                                                              # 상쇄: k 짝의 곱이 부호만 다르다
                A[:, 1::2] = A[:, 0::2]
                B[:, 1::2] = B[:, 0::2] ^ 0x8000
            cu = ((r.integers(0, 2, (M, N)).astype(np.uint32) << 31) |
                  ((127 + r.integers(-60 if t != 5 else 25, 61 if t != 5 else 35, (M, N))).astype(np.uint32) << 23) |
                  r.integers(0, 1 << 23, (M, N)).astype(np.uint32))
            cu[0, 0], cu[0, 1], cu[1, 0] = 0, 0x80000000, r.integers(1, 1 << 23)    # 0 · −0 · 비정규수
            c = cu.view(f32)
            got = C.텐서곱합(np.broadcast_to(A[:, None, :], (M, N, 16)), np.broadcast_to(B[None, :, :], (M, N, 16)), c, 계열)
            for i in range(M):
                for j in range(N):
                    n += 1
                    다름 += int(_f32비트(got[i, j]) != _f32비트(_MMA유리(A[i], B[j], c[i, j], 계열)))
        확인(f"BF16 — 텐서곱합(계열 {계열}) 대 계약 문장을 항 하나씩 옮긴 정확한 유리수 셈", 다름 == 0, f"다른 칸 {다름} / {n}")
    경우 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bf16텐서경우.json"), encoding="utf-8"))["경우"]
    for 계열 in ("H", "A"):
        다름, n = 0, 0
        for k in (k for k in 경우 if k["계열"] == 계열):
            A = np.array([int(x, 16) for x in k["A"].split()], np.uint16).reshape(16, 16)
            B = np.array([int(x, 16) for x in k["B"].split()], np.uint16).reshape(16, 8)
            c = np.array([int(x, 16) for x in k["C"].split()], np.uint32).reshape(16, 8).view(f32)
            d = np.array([int(x, 16) for x in k["D"].split()], np.uint32).reshape(16, 8).view(f32)
            got = C.텐서곱합(np.broadcast_to(A[:, None, :], (16, 8, 16)), np.broadcast_to(B.T[None, :, :], (16, 8, 16)), c, 계열)
            다름 += 다른칸(got, d)
            n += d.size
        확인(f"BF16 — 텐서곱합(계열 {계열}) 대 하드웨어 출력({'H100' if 계열 == 'H' else 'RTX 4070 Ti'} — 시험/bf16텐서경우.json)", n > 0 and 다름 == 0,
             f"다른 칸 {다름} / {n}")
    x = 활성값(r, 6, 128)[:, :100].copy()
    w = _bf16무작위(r, (40, 100), 6)
    치 = r.standard_normal(40).astype(f32)
    for 계열 in ("H", "A"):
        한 = C.행렬곱BF16(x, w, 치, 계열, 칸한도=1 << 30)
        여럿 = C.행렬곱BF16(x, w, 치, 계열, 칸한도=6 * 16 * 7)
        확인(f"BF16 — 행렬곱BF16(계열 {계열}) 열을 청크로 나눠도 같은 비트", 다른칸(한, 여럿) == 0, f"다른 칸 {다른칸(한, 여럿)}")
        x2 = x.copy()
        x2[1:] = 활성값(r, 5, 128)[:, :100]
        확인(f"BF16 — 행렬곱BF16(계열 {계열}) 다른 행을 바꿔도 행 0 은 같은 비트", 다른칸(C.행렬곱BF16(x2, w, 치, 계열)[0], 한[0]) == 0)
        x3 = np.concatenate([x, np.zeros((6, 12), f32)], 1)
        w3 = np.concatenate([w, np.zeros((40, 12), np.uint16)], 1)
        확인(f"BF16 — 행렬곱BF16(계열 {계열}) 깊이 100 의 0 채우기 = 0 을 붙인 깊이 112", 다른칸(C.행렬곱BF16(x3, w3, 치, 계열), 한) == 0)
        빠른 = C.행렬곱BF16빠른(x, w, 치, 계열, 일꾼=3, 열덩이=16)               # B2-3 — 빠른 판(CPU 참조의 8B 용)은 같은 비트
        확인(f"BF16 — 행렬곱BF16빠른(계열 {계열}) = 행렬곱BF16 (행 6 · 열 40 · 깊이 100 · 활성값 fp32)", 다른칸(빠른, 한) == 0, f"다른 칸 {다른칸(빠른, 한)}")
        for M, N, K, 넓이 in ((5, 70, 96, 40), (3, 33, 160, 120)):              # 넓은 지수 — 비정규수 · 0 · 잘림이 큰 항
            x4 = C.bf16값(_bf16무작위(r, (M, K), 넓이)).astype(f32)
            w4 = _bf16무작위(r, (N, K), 넓이)
            치4 = r.standard_normal(N).astype(f32)
            느림4 = C.행렬곱BF16(x4, w4, 치4, 계열)
            빠름4 = C.행렬곱BF16빠른(x4, w4, 치4, 계열, 일꾼=3, 열덩이=16)
            확인(f"BF16 — 행렬곱BF16빠른(계열 {계열}) = 행렬곱BF16 (행 {M} · 열 {N} · 깊이 {K} · 지수 ±{넓이})", 다른칸(느림4, 빠름4) == 0,
                 f"다른 칸 {다른칸(느림4, 빠름4)}")
    A = _bf16무작위(r, (64, 16), 40)
    B = _bf16무작위(r, (64, 16), 40)
    c = np.zeros((64, 64), f32)
    차 = 다른칸(C.텐서곱합(np.broadcast_to(A[:, None, :], (64, 64, 16)), np.broadcast_to(B[None], (64, 64, 16)), c, "H"),
              C.텐서곱합(np.broadcast_to(A[:, None, :], (64, 64, 16)), np.broadcast_to(B[None], (64, 64, 16)), c, "A"))
    print(f"(기록) BF16 — 같은 입력에서 계열 H 와 A 가 다른 칸 {차} / 4096", flush=True)


def _F16유리(u):
    """계약 2.3 의 1 을 정확한 유리수로: fp32 비트 u(유한) → F16 비트 — 그 크기의 F16 칸(2^(max(e, −14) − 10))으로 가장 가까운 쪽, 같으면
    짝수, 2¹⁶ 이상이 되면 무한."""
    x = _f32유리(u)
    부호 = (int(u) >> 31) & 1
    if x == 0:
        return 부호 << 15
    a = abs(x)
    밑 = max(_바닥지수(a), -14) - 10
    q = a / Fraction(2) ** 밑
    n = q.numerator // q.denominator
    나머지 = q - n
    if 나머지 > Fraction(1, 2) or (나머지 == Fraction(1, 2) and n % 2 == 1):
        n += 1
    v = n * Fraction(2) ** 밑
    if v >= Fraction(2) ** 16:
        return (부호 << 15) | 0x7C00
    return (부호 << 15) | int(np.float16(float(v)).view(np.uint16))


def _f16무작위(r, 모양, 넓이=14):
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 15
    v = 부호 | (np.clip(15 + r.integers(-넓이, 넓이 + 1, n), 1, 30).astype(np.uint32) << 10) | r.integers(0, 1024, n).astype(np.uint32)
    k = r.random(n)
    v = np.where(k < 0.06, 부호, v)                                                  # 0 · −0
    v = np.where((k >= 0.06) & (k < 0.14), 부호 | r.integers(1, 1024, n).astype(np.uint32), v)   # F16 의 비정규수
    return v.astype(np.uint16).reshape(모양)


def _F16어텐션입력(r, 길이):
    """계약 2.3 의 시험 입력 [길이][128] 셋 — 블록(32)마다 크기가 다르고, 0 인 행 · F16 의 비정규수가 되는 블록 · 큰 값(점수를 한 키로 몰거나
    F16 의 끝 둘레)을 섞는다. 모두 F16 범위 안."""
    def 블록(lo, hi):
        return (r.standard_normal((길이, 128)) * np.repeat(2.0 ** r.integers(lo, hi, (길이, 4)), 32, 1)).astype(f32)
    q, k, v = 블록(-3, 1), 블록(-4, 2), 블록(-8, 6)
    k[5, :32] = 0.0
    k[7, 32:64] *= f32(2.0 ** -20)
    k[9, 0] = 300.0
    v[11] = 0.0
    v[13, 64:96] *= f32(2.0 ** -22)
    v[17, 3] = 60000.0
    q[19, 96:] *= f32(2.0 ** -18)
    return q, k, v


def _F16어텐션문장(qb, kb, vb, p, 계열):
    """계약 2.3 의 1 ~ 6 과 3 절을 행 p 하나에 문장의 차례로 — 키마다 점수의 MMA 사슬(묶음 j = 0 … 7), 타일마다 m · e · l · P(가린 키 · 글
    밖의 키는 P = 0, 글 밖의 값은 0), 칸 d 마다 가중합의 MMA 사슬(묶음 i = 0 … 3), 타일 병합 · 그룹 병합."""
    n = kb.shape[0]
    그룹들 = []
    for g0 in range(0, p + 1, 1024):
        M = L = O = None
        for t0 in range(g0, min(g0 + 1024, p + 1), 64):
            s = np.full(64, f32(-3.0e38), f32)
            for i in range(64):
                t = t0 + i
                if t > p:
                    continue
                c = f32(0.0)
                for j in range(8):
                    c = C.텐서곱합(qb[p, 16 * j:16 * j + 16], kb[t, 16 * j:16 * j + 16], c, 계열, "f16")
                s[i] = C.곱(c, C.점수눈금2)
            m = s.max()
            보임 = np.arange(t0, t0 + 64) <= p
            e = np.where(보임, C.지수2(C.빼기(s, m)), f32(0)).astype(f32)
            l = f32(int(np.rint((e * f32(8388608.0)).astype(f32)).astype(np.int64).sum())) * f32(2.0 ** -23)
            P = np.where(보임, C.F16로(e), np.uint16(0)).astype(np.uint16)
            V = np.zeros((64, 128), np.uint16)
            V[:min(64, n - t0)] = vb[t0:min(t0 + 64, n)]
            U = np.zeros(128, f32)
            for d in range(128):
                u = f32(0.0)
                for i in range(4):
                    u = C.텐서곱합(P[16 * i:16 * i + 16], V[16 * i:16 * i + 16, d], u, 계열, "f16")
                U[d] = u
            if M is None:
                M, L, O = m, l, U
            else:
                M2 = max(M, m)
                가, 나 = C.지수2(C.빼기(M, M2)), C.지수2(C.빼기(m, M2))
                L = C.fma32(l, 나, C.곱(L, 가))
                O = C.fma32(U, 나, C.곱(O, 가))
                M = M2
        그룹들.append((M, L, O))
    M, L, O = 그룹들[0]
    for m, l, o in 그룹들[1:]:
        M2 = max(M, m)
        가, 나 = C.지수2(C.빼기(M, M2)), C.지수2(C.빼기(m, M2))
        L = C.fma32(l, 나, C.곱(L, 가))
        O = C.fma32(o, 나, C.곱(O, 가))
        M = M2
    return C.나눔(O, L)


def 시험_F16어텐션(r):
    """GeulPUv2 텐서 코어 어텐션 A1 — 계약 2.3(16비트 파일의 빠른 모드의 어텐션): F16로 대 정확한 유리수의 가까운 쪽(같으면 짝수) · F16넘침,
    텐서곱합(F16 피연산자 — 비정규 지수 −14) 대 계약 문장을 항 하나씩 옮긴 유리수 셈(계열 H · A), 어텐션F16 대 계약 문장을 행 하나씩 옮긴
    계산(위치 1,100 의 끝 행 — 그룹 둘 · 위치 200 의 앞 행), 한 행을 생성 스텝처럼(뒤의 키 없이) 따로 셈해도 같은 비트."""
    # 1. F16로 — 넓은 크기, 같은 거리(F16 칸의 한가운데), F16 의 비정규수, 넘침 둘레, 0 · −0, 짧은실수의 비정규수
    u = r.integers(0x2E800000, 0x47A00000, 20000).astype(np.uint32) | (r.integers(0, 2, 20000).astype(np.uint32) << 31)
    u[:300] = (u[:300] & 0xFFFFE000) | 0x1000                                       # F16 정규수 칸의 한가운데
    u[300:400] = (r.integers(102, 113, 100).astype(np.uint32) << 23) | r.integers(0, 1 << 23, 100).astype(np.uint32)   # 2⁻²⁵ … 2⁻¹⁴
    u[400:416] = [0x477FE000, 0x477FEFFF, 0x477FF000, 0x47800000, 0xC77FF000, 0x00000000, 0x80000000, 0x00000001,
                  0x80000001, 0x33000000, 0x33400000, 0x33800000, 0x38800000, 0x387FC000, 0x387FE000, 0xB3000001]
    got = C.F16로(u.view(f32))
    다름 = sum(int(got[i]) != _F16유리(u[i]) for i in range(len(u)))
    확인("계약 2.3 — F16로 대 정확한 유리수의 가까운 쪽(같으면 짝수), 20,000 값(같은 거리 · F16 비정규수 · 넘침 둘레 · 0 · −0)", 다름 == 0,
         f"다른 값 {다름}")
    넘 = C.F16넘침(np.array([65504.0, 65519.99, 65520.0, -65520.0, 1e30, -3.0, 0.0, 2.0 ** -30], f32))
    확인("계약 2.3 — F16넘침: 65,504 · 65,519.99 는 넘치지 않고 65,520 · −65,520 · 10³⁰ 은 넘친다", 넘 == 3, f"센 수 {넘}")
    # 2. 텐서곱합(F16 피연산자) 대 계약 문장을 항 하나씩 옮긴 정확한 유리수 셈
    for 계열 in ("H", "A"):
        다름, n = 0, 0
        for t in range(6):
            M, N = 4, 6
            A = _f16무작위(r, (M, 16), 14 if t < 3 else 3)
            B = _f16무작위(r, (N, 16), 14 if t < 3 else 3)
            if t == 4:                                                              # 상쇄: k 짝의 곱이 부호만 다르다
                A[:, 1::2] = A[:, 0::2]
                B[:, 1::2] = B[:, 0::2] ^ 0x8000
            cu = ((r.integers(0, 2, (M, N)).astype(np.uint32) << 31) |
                  ((127 + r.integers(-60 if t != 5 else 25, 61 if t != 5 else 35, (M, N))).astype(np.uint32) << 23) |
                  r.integers(0, 1 << 23, (M, N)).astype(np.uint32))
            cu[0, 0], cu[0, 1], cu[1, 0] = 0, 0x80000000, r.integers(1, 1 << 23)    # 0 · −0 · 비정규수
            c = cu.view(f32)
            got = C.텐서곱합(np.broadcast_to(A[:, None, :], (M, N, 16)), np.broadcast_to(B[None, :, :], (M, N, 16)), c, 계열, "f16")
            for i in range(M):
                for j in range(N):
                    n += 1
                    다름 += int(_f32비트(got[i, j]) != _f32비트(_MMA유리(A[i], B[j], c[i, j], 계열, "f16")))
        확인(f"계약 2.3 — 텐서곱합(F16 피연산자, 계열 {계열}) 대 계약 문장을 항 하나씩 옮긴 정확한 유리수 셈", 다름 == 0, f"다른 칸 {다름} / {n}")
    # 3 · 4. 어텐션F16 대 계약 문장을 행 하나씩 옮긴 계산, 한 행을 따로 셈해도 같은 비트
    얻은것 = {}
    for 길이, 첫행, 행들, p in ((1100, 1036, (1036, 1063, 1099), 1063), (200, 0, (0, 63, 64, 199), 64)):
        q, k, v = _F16어텐션입력(r, 길이)
        qb, kb, vb = C.F16로(q), C.F16로(k), C.F16로(v)
        for 계열 in ("H", "A"):
            C.F16어텐션 = 계열
            얻음 = C.어텐션(q, k, v, 첫행=첫행)
            하나 = C.어텐션(q[:p + 1], k[:p + 1], v[:p + 1], 첫행=p)     # 프롬프트에서 가린 키가 생성 스텝에서는 글 밖이다
            C.F16어텐션 = None
            얻은것[(길이, 계열)] = 얻음
            기대 = np.stack([_F16어텐션문장(qb, kb, vb, p_, 계열) for p_ in 행들])
            d = 다른칸(얻음[np.array(행들) - 첫행], 기대)
            확인(f"계약 2.3 — 어텐션F16(계열 {계열}) 대 계약 문장을 행 하나씩 옮긴 계산(위치 {길이}, 행 {', '.join(map(str, 행들))})", d == 0,
                 f"불일치 {d} / {기대.size}")
            확인(f"계약 2.3 — 어텐션F16(계열 {계열}) 행 {p} 를 생성 스텝처럼(뒤의 키 없이) 따로 셈해도 같은 비트", 다른칸(하나[0], 얻음[p - 첫행]) == 0)
    차 = 다른칸(얻은것[(1100, "H")], 얻은것[(1100, "A")])
    print(f"(기록) 계약 2.3 — 같은 입력(위치 1,100 의 끝 행 64)에서 계열 H 와 A 가 다른 칸 {차} / {얻은것[(1100, 'H')].size}", flush=True)


def _엔그램_tf(토큰, 앞토큰, 곱수, 시작, 크기, eos, 헤드):
    """transformers 의 Qwen4ExpTextNGramEmbedding.forward(_shift_right_ignore_eos · 곱 · XOR · remainder)를 numpy int64 로 옮긴 것 — 엔그램행 의
    대조용(같은 정수 식의 다른 구현)."""
    n = len(곱수)
    역사 = np.array(list(앞토큰) + list(토큰), np.int64)[None, :]
    L = 역사.shape[1]
    위치 = np.arange(L)
    eos위치 = np.where(역사 == eos, 위치, -1)
    앞eos = np.concatenate([np.full((1, 1), -1), np.maximum.accumulate(eos위치, 1)[:, :-1]], 1)
    구간위치 = 위치[None, :] - (앞eos + 1)
    밀린 = []
    for 밀기 in range(n):
        원 = 위치 - 밀기
        모음 = 역사[:, np.maximum(원, 0)]
        밀린.append(np.where((구간위치 >= 밀기) & (원[None, :] >= 0), 모음, eos))
    덩이 = []
    for m in range(2, n + 1):
        섞 = 밀린[0] * np.int64(곱수[0])
        for j in range(1, m):
            섞 = np.bitwise_xor(섞, 밀린[j] * np.int64(곱수[j]))
        a, b = (m - 2) * 헤드, (m - 1) * 헤드
        덩이.append(np.remainder(섞[..., None], np.asarray(크기[a:b], np.int64)[None, None, :]) + np.asarray(시작[a:b], np.int64)[None, None, :])
    return np.concatenate(덩이, -1)[0, n - 1:]


def 시험_qwen4(r):
    """0.26.0 26-1 — 계약 4.16(Qwen4): 하이퍼커넥션 · QSA · n-gram 임베딩의 함수 대 계약 문장(칸 하나씩), 고르기 · 선택한 어텐션의 성질,
    n-gram 행 대 transformers 의 식."""
    흐름, D, R = 4, 64, 5
    x = (r.standard_normal((R, 흐름 * D)) * r.uniform(0.01, 8, (R, 1))).astype(f32)
    w = r.uniform(0.5, 1.5, 흐름 * D).astype(f32)
    n = C.흐름정규화(x, w, 흐름)
    따로 = np.concatenate([C.rms정규화(x[:, s * D:(s + 1) * D], w[s * D:(s + 1) * D]) for s in range(흐름)], 1)
    확인("계약 4.16 — 흐름정규화 = 흐름마다 RMSNorm(가중치의 그 흐름 칸)", 다른칸(n, 따로) == 0)
    g = C.시그모이드((r.standard_normal((R, 흐름 * D)) * 3).astype(f32))
    m = C.흐름섞기(n, g, 흐름)
    문장 = np.empty((R, D), f32)
    for i in range(R):
        for c in range(D):
            p = C.곱(g[i, c], n[i, c])
            for s in range(1, 흐름):
                p = C.fma32(g[i, s * D + c], n[i, s * D + c], p)
            문장[i, c] = C.곱(p, f32(0.25))
    항 = g.astype(np.float64).reshape(R, 흐름, D) * n.astype(np.float64).reshape(R, 흐름, D)
    상대 = float(np.max(np.abs(m - 항.mean(1)) / (np.abs(항).mean(1) + 1e-30)))      # 부호가 섞인 합 — 항의 크기(|항| 의 평균)에 견준다
    확인("계약 4.16 — 흐름섞기 대 계약 문장(곱 → 곱해더하기 차례 → × 1/4), fp64 평균과의 차이가 |항| 평균의 2⁻²⁰ 안",
         다른칸(m, 문장) == 0 and 상대 < 2.0 ** -20, f"{상대:.1e}")
    z = (r.standard_normal((R, 흐름)) * 6).astype(f32)
    wi = C.흐름주입무게(z, 흐름)
    문장 = np.array([[C.곱(C.시그모이드(np.array([C.곱(z[i, s], f32(0.25))], f32))[0], f32(2)) for s in range(흐름)] for i in range(R)], f32)
    yb = r.standard_normal((R, D)).astype(f32)
    x2 = C.흐름더하기(x, yb, wi, 흐름)
    문장2 = np.array([[C.fma32(wi[i, c // D], yb[i, c % D], x[i, c]) for c in range(흐름 * D)] for i in range(R)], f32)
    확인("계약 4.16 — 흐름주입무게 = 2σ(z/4) · 흐름더하기 = 흐름마다 곱해더하기(w_s, y, x_s) 대 계약 문장, 무게는 (0, 2) 안",
         다른칸(wi, 문장) == 0 and 다른칸(x2, 문장2) == 0 and bool(((wi > 0) & (wi < 2)).all()))
    k = (r.standard_normal((11, 128)) * r.uniform(0.1, 9, (11, 1))).astype(f32)
    kb = C.블록평균(k, 4)
    문장 = np.stack([C.곱(C.더(C.더(C.더(k[4 * b], k[4 * b + 1]), k[4 * b + 2]), k[4 * b + 3]), f32(0.25)) for b in range(2)])
    확인("계약 4.16 — 블록평균: 다 찬 블록 둘(11 행 — 덜 찬 블록은 없음), 토큰 차례의 더하기 → × 1/4 대 계약 문장",
         kb.shape == (2, 128) and 다른칸(kb, 문장) == 0)
    # 인덱서 점수 — 헤드 4 · 128, 계약 문장(헤드 · 블록 32 마다의 정수 합과 곱 · 곱해더하기) 대 함수, fp64 와의 차이
    q = (r.standard_normal((6, 4 * 128)) * r.uniform(0.05, 6, (6, 1))).astype(f32)
    kbs = (r.standard_normal((9, 128)) * r.uniform(0.05, 6, (9, 1))).astype(f32)
    s = C.QSA점수(q, kbs, 4)
    Dk, Ek = C.자리로(kbs, 2)
    nk, Pk = Dk[1] * 256 + Dk[0], C.거듭제곱(Ek)
    문장 = np.empty((6, 9), f32)
    for i in range(6):
        Dq, Eq = C.자리로(q[i:i + 1].reshape(4, 128), 2)
        nq, Pq = Dq[1] * 256 + Dq[0], C.거듭제곱(Eq)
        for b in range(9):
            합 = None
            for h in range(4):
                sh = None
                for j in range(4):
                    u = f32(float(int(np.dot(nq[h, 32 * j:32 * j + 32], nk[b, 32 * j:32 * j + 32]))))
                    부분 = C.곱(u, Pq[h, j])
                    sh = C.곱(부분, Pk[b, j]) if j == 0 else C.fma32(부분, Pk[b, j], sh)
                rh = sh if sh > 0 else f32(0)
                합 = rh if 합 is None else C.더(합, rh)
            문장[i, b] = C.곱(합, C.점수눈금(128))
    참 = np.maximum(np.einsum("ihd,bd->ibh", q.astype(np.float64).reshape(6, 4, 128), kbs.astype(np.float64)), 0).sum(-1) / math.sqrt(128)
    상대 = float(np.max(np.abs(s - 참) / (np.abs(참).max() + 1e-30)))
    확인("계약 4.16 — QSA점수 대 계약 문장(헤드 · 블록 32 마다), fp64 와의 차이 2⁻¹² 안(최댓값 대비)", 다른칸(s, 문장) == 0 and 상대 < 2.0 ** -12,
         f"차이 {상대:.1e}")
    # QSA 고르기 — 토큰 2,051 까지는 모든 키, 그 뒤는 예산 2,048 + 덜 찬 블록, 같은 점수는 작은 번호 먼저
    T = 2101
    B = T // 4
    점수 = r.integers(0, 50, (T, B)).astype(f32)                       # 같은 점수가 많게
    위치 = np.arange(T)
    고른 = C.QSA고르기(점수, 위치, T)
    인과 = np.arange(T)[None, :] <= 위치[:, None]
    좋음 = bool((고른[:2051] == 인과[:2051]).all() and not (고른 & ~인과).any())
    for p in (2051, 2052, 2060, 2100):
        c = (p + 1) // 4
        블록고른 = 고른[p, :4 * c].reshape(c, 4)
        좋음 &= bool((블록고른.all(1) | ~블록고른.any(1)).all()) and int(블록고른.all(1).sum()) == min(c, 512)
        좋음 &= bool(고른[p, 4 * c:p + 1].all())
        안, 밖 = 점수[p, :c][블록고른.all(1)], 점수[p, :c][~블록고른.all(1)]
        if len(밖):
            좋음 &= bool(안.min() >= 밖.max())
            같은 = np.nonzero(점수[p, :c] == 안.min())[0]                  # 문턱의 같은 점수 — 작은 번호가 들었다
            좋음 &= bool(블록고른.all(1)[같은].tolist() == sorted(블록고른.all(1)[같은].tolist(), reverse=True))
    확인("계약 4.16 — QSA고르기: 위치 + 1 ≤ 2,051 은 모든 키, 그 뒤는 블록 512 개(점수 위) + 덜 찬 블록, 같은 점수는 작은 번호 먼저, 미래 키 없음", 좋음)
    # 선택한 어텐션 — 창의 마스크 = 창, 모든 키 = 선택 없음, 고르지 않은 키의 값을 바꿔도 같은 비트(묶음 둘을 넘는 길이)
    n_ = 1200
    qa, ka, va = (r.standard_normal((n_, 128)).astype(f32) for _ in range(3))
    인과 = np.arange(n_)[None, :] <= np.arange(n_)[:, None]
    창 = 100
    a1 = C.어텐션(qa, ka, va, 선택=인과 & ((np.arange(n_)[:, None] - np.arange(n_)[None, :]) < 창), 첫행=900)
    a2 = C.어텐션(qa, ka, va, 창=창, 첫행=900)
    a3 = C.어텐션(qa, ka, va, 선택=인과, 첫행=1100)
    a4 = C.어텐션(qa, ka, va, 첫행=1100)
    sel = 인과 & (r.random((n_, n_)) < 0.3)
    sel[np.arange(n_), np.arange(n_)] = True
    ka2, va2 = ka.copy(), va.copy()
    안씀 = ~sel[1150:].any(0)
    ka2[안씀], va2[안씀] = ka2[안씀] * 3 + 1, -va2[안씀]
    a5 = C.어텐션(qa, ka, va, 선택=sel, 첫행=1150)
    a6 = C.어텐션(qa, ka2, va2, 선택=sel, 첫행=1150)
    확인("계약 4.16 — 선택한 어텐션: 창의 마스크 = 창(4.12), 모든 키 = 선택 없음, 고르지 않은 키를 바꿔도 같은 비트(길이 1,200 — 묶음 둘)",
         다른칸(a1, a2) == 0 and 다른칸(a3, a4) == 0 and 다른칸(a5, a6) == 0)
    # n-gram 행 — transformers 의 식과 같은 정수, 청크로 나눠도 같은 행
    eos = 7
    V = 248320
    한 = (1 << 63) // V // 2
    곱수 = [2 * int(r.integers(0, 한)) + 1 for _ in range(3)]
    크기 = [int(v) for v in (10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079, 10091, 10093, 10099, 10103, 10111, 10133, 10139, 10141)]
    시작 = np.concatenate([[0], np.cumsum(크기)[:-1]]).tolist()
    좋음 = True
    for 씨 in range(4):
        토큰 = r.integers(0, V, 60)
        토큰[r.integers(0, 60, 6)] = eos
        if 씨 == 0:
            토큰[:3] = eos
        행, 끝 = C.엔그램행(토큰, [eos, eos], 곱수, 시작, 크기, eos, 8)
        좋음 &= bool((행 == _엔그램_tf(토큰, [eos, eos], 곱수, 시작, 크기, eos, 8)).all())
        행1, 앞 = C.엔그램행(토큰[:23], [eos, eos], 곱수, 시작, 크기, eos, 8)
        행2, 끝2 = C.엔그램행(토큰[23:], 앞, 곱수, 시작, 크기, eos, 8)
        좋음 &= bool((np.concatenate([행1, 행2]) == 행).all()) and 끝2 == 끝
    확인("계약 4.16 — 엔그램행 = transformers 의 식(EOS 로 끊기 · 곱 · XOR · 나머지 — 64 비트 정수), 청크로 나눠도 같은 행", 좋음)
    # PLE 게이트 — 계약 문장, z = 0 이면 0.5
    키 = (r.standard_normal((R, 흐름 * D)) * 2).astype(f32)
    질의 = (r.standard_normal((R, 흐름 * D)) * 2).astype(f32)
    질의[0, :D] = 0                                                   # 흐름 0 의 점수 0
    gt = C.PLE게이트(키, 질의, 흐름)
    c = C.역제곱근상수(D)
    문장 = np.empty((R, 흐름), f32)
    for i in range(R):
        for s in range(흐름):
            p = [f32(0)] * 256
            for cc in range(D):
                p[cc % 256] = C.더(p[cc % 256], C.곱(키[i, s * D + cc], 질의[i, s * D + cc]))
            접기 = 128
            while 접기:
                for t in range(접기):
                    p[t] = C.더(p[t], p[t + 접기])
                접기 //= 2
            zz = C.곱(p[0], c)
            a = C.제곱근(np.array([max(abs(float(zz)), float(f32(1e-6)))], f32))[0]
            u = a if zz > 0 else (-a if zz < 0 else f32(0))
            문장[i, s] = C.시그모이드(np.array([u], f32))[0]
    확인("계약 4.16 — PLE게이트 대 계약 문장(가닥 합 · 1/√D · 부호를 지킨 제곱근 · σ), 점수 0 이면 0.5", 다른칸(gt, 문장) == 0 and gt[0, 0] == f32(0.5))
    # 간격 있는 합성곱 — 계약 문장, 청크 = 한 번에, 간격 1 = 합성곱4(4.10)
    rr = r.standard_normal((40, 24)).astype(f32)
    ww = r.standard_normal((24, 4)).astype(f32)
    y, 상태 = C.팽창합성곱(rr, ww, 3)
    문장 = np.empty_like(rr)
    rp = np.concatenate([np.zeros((9, 24), f32), rr])
    for t in range(40):
        for ch in range(24):
            v = C.곱(ww[ch, 0], rp[t, ch])
            for j in range(1, 4):
                v = C.fma32(ww[ch, j], rp[t + 3 * j, ch], v)
            문장[t, ch] = v
    y1, s1 = C.팽창합성곱(rr[:17], ww, 3)
    y2, s2 = C.팽창합성곱(rr[17:], ww, 3, s1)
    y4, _ = C.합성곱4(rr, ww)
    y5, _ = C.팽창합성곱(rr, ww, 1)
    확인("계약 4.16 — 팽창합성곱(간격 3) 대 계약 문장, 청크로 나눠도 같은 비트 · 상태, 간격 1 = 합성곱4",
         다른칸(y, 문장) == 0 and 다른칸(np.concatenate([y1, y2]), y) == 0 and 다른칸(s2, 상태) == 0 and 다른칸(y4, y5) == 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    r = np.random.default_rng(27)
    시험_상수()
    시험_fma32(r)
    시험_행렬곱(r)
    시험_K(r)
    시험_IQ4_NL()
    시험_최솟값(3)
    시험_최솟값(7)
    시험_규칙R(r)
    시험_머리정규화(r)
    시험_로그확률(r)
    시험_KV8(r)
    시험_F2(r)
    시험_가중치16(r)
    시험_GDN(r)
    시험_MoE(r)
    시험_gemma4(r)
    시험_gemma3(r)
    시험_gemma2()
    시험_gemma4e(r)
    시험_gemma4moe(r)
    시험_deepseek2(r)
    시험_inkling2(r)
    시험_J곱(r)
    시험_J파일(r)
    시험_BF16(r)
    시험_F16어텐션(r)
    시험_qwen4(r)
    print("계약 자체 시험:", "모두 통과" if not 실패 else f"못 미침 {실패}", flush=True)
    return 0 if not 실패 else 1


if __name__ == "__main__":
    sys.exit(main())
