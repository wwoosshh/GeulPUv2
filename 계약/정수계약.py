#!/usr/bin/env python3
"""6단계 — 정수 블록 계약의 CPU 참조 구현(numpy). 정수는 정확히(int64), 짧은실수 연산은 IEEE 754 그대로(numpy float32 의 RN),
곱해더하기는 반올림 한 번을 정확히 에뮬레이션한다. GPU 의 커널(3단계/커널생성.py 의 정수로 · 정수타일선형 · 생성메가의 정수 판)과
비트까지 같아야 한다(6a). 계약은 3단계/커널생성.py 의 설명 그대로:

  E = ⌊log₂ max|x|⌋ (최댓값 0 이면 −98, [−98, 100] 로), n = 가까운정수(x · 2^(29 − E)), 균형 256진 네 자리 D₀ … D₃,
  S_j = Σ D_j · q (정확), v_j = S_j · 2^(8j + E − 29) (정확), u = ((v₃ + v₂) + v₁) + v₀, y ← 곱해더하기(u, d, y) (블록 차례),
  출력 = y + 치우침.
8단계 — 자리 둘(자리수=2): n = 가까운정수(x · 2^(13 − E)), |n| ≤ 2¹⁴, D₀ ∈ [−128, 127], D₁ ∈ [−64, 64], v_j = S_j · 2^(8j + E − 13),
u = v₁ + v₀. 일반으로 자리수 m 의 고정소수점 비트는 P = 8m − 3.
31단계 — 짧은실수 연산은 규칙 R(비정규수 버림 — 아래 비정규수버림 의 설명)을 따른다.
"""
import numpy as np

f32 = np.float32

# ── 31단계 — 짧은실수 규칙 R(비정규수 버림 — 문서/31단계.md): 비정규수 입력은 부호를 지킨 0 으로 읽고, 결과는 가수 24 비트로(지수 제한
#    없이) 반올림한 크기가 2⁻¹²⁶ 보다 작으면 부호를 지킨 0. GPU 는 PTX 의 .ftz(모듈 소스의 (* 비정규수버림 *) 표시)가, Vulkan 은 비정규수
#    버림 모드가 이 규칙을 낸다(31d — NVIDIA Vulkan · Intel Vulkan · PTX .ftz 가 경계값까지 모두 이 규칙). numpy 는 IEEE(비정규수 그대로)라
#    짧은실수 연산을 아래 함수(곱 · 더 · 빼기 · 나눔 · 제곱근 · fma32)로 해서 같은 규칙을 낸다. 비정규수버림 = False 면 IEEE 그대로 —
#    표시가 없는 모듈(GPT-2 판 · 14단계의 파이썬판 Qwen2 — 3 ~ 16단계의 기록)과 견줄 때(시험/공통.py 가 끈다).
비정규수버림 = True
막정규 = f32(2.0 ** -126)
_문턱 = 2.0 ** -126 - 2.0 ** -151        # fp64: 정확한 값의 크기가 이보다 작으면 가수 24 비트로(지수 제한 없이) 반올림한 값이 2⁻¹²⁶ 아래


def 버림(x):
    """규칙 R 의 입력 읽기 — 비정규수를 부호를 지킨 0 으로(비정규수버림 이 거짓이면 그대로)."""
    x = np.asarray(x, f32)
    if not 비정규수버림:
        return x
    return np.where(np.abs(x) < 막정규, np.copysign(f32(0), x), x).astype(f32)


def 곱(a, b):
    """짧은실수 a · b (반올림 하나) — 규칙 R. fp64 의 곱은 정확하다(가수 24 + 24 비트)."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    if not 비정규수버림:
        return (a * b).astype(f32)
    p = 버림(a).astype(np.float64) * 버림(b).astype(np.float64)
    return np.where(np.abs(p) < _문턱, np.copysign(0.0, p), p).astype(f32)


def 더(a, b):
    """짧은실수 a + b (반올림 하나) — 규칙 R. 정규수(또는 0) 둘의 합이 2⁻¹²⁶ 아래면 늘 정확해서, IEEE 결과의 비정규수를 버리면 된다."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    if not 비정규수버림:
        return (a + b).astype(f32)
    return 버림((버림(a) + 버림(b)).astype(f32))


def 빼기(a, b):
    """짧은실수 a − b = 더(a, −b)."""
    return 더(a, -np.asarray(b, f32))


def 나눔(a, b):
    """짧은실수 a / b (바른 반올림) — 규칙 R. IEEE 결과가 비정규수면 0. IEEE 결과가 정확히 2⁻¹²⁶ 인데 정확한 몫이 그보다 작은 것은
    몫이 2⁻¹²⁶(1 − 2⁻²⁴) 일 때뿐이다(짧은실수 둘의 몫은 2⁻¹²⁶(1 − 2⁻²⁵) 과 2⁻¹²⁶ 사이에 오지 않는다) — 지수 제한 없이 반올림하면
    2⁻¹²⁶ 아래라 0."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    if not 비정규수버림:
        return (a / b).astype(f32)
    a, b = 버림(a), 버림(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        r = (a / b).astype(f32)
    작음 = (np.abs(r) < 막정규) | ((np.abs(r) == 막정규) & (np.abs(a.astype(np.float64)) < 2.0 ** -126 * np.abs(b.astype(np.float64))))
    return np.where(작음, np.copysign(f32(0), r), r).astype(f32)


def 제곱근(x):
    """짧은실수 √x (바른 반올림) — 규칙 R 은 입력만(결과는 비정규수가 될 수 없다)."""
    return np.sqrt(버림(x)).astype(f32)


def fma32(a, b, c):
    """짧은실수 a · b + c 를 반올림 한 번으로(가까운 쪽, 같으면 짝수) — fp64 로 곱하고(정확) 더한 뒤, 그 합이 짧은실수 두 수의
    한가운데에 떨어졌을 때만 오차의 부호(TwoSum)로 바로잡는다. a · b 는 fp64 안에서 정확해야 한다(가수 합 53 비트 이하).
    규칙 R(31단계): 입력의 비정규수는 0, 정확한 값(= r + err)의 크기가 _문턱 보다 작으면 부호를 지킨 0."""
    a, b, c = (버림(v).astype(np.float64) for v in (a, b, c))
    p = a * b
    r = p + c
    bb = r - p
    err = (p - (r - bb)) + (c - bb)                       # p + c = r + err (정확)
    f = r.astype(f32)
    fd = f.astype(np.float64)
    lo = np.where(fd <= r, f, np.nextafter(f, f32(-np.inf)))
    hi = np.where(fd <= r, np.nextafter(f, f32(np.inf)), f)
    mid = (lo.astype(np.float64) + hi.astype(np.float64)) / 2
    tie = (r == mid) & (err != 0)
    g = np.where(tie, np.where(err > 0, hi, lo), f).astype(f32)
    if not 비정규수버림:
        return g
    ar = np.abs(r)
    작음 = (ar < _문턱) | ((ar == _문턱) & np.where(r > 0, err < 0, err > 0))
    return np.where(작음, np.copysign(f32(0), r).astype(f32), g).astype(f32)


def 자리로(x, 자리수=4):
    """x [행][깊이] (짧은실수) → (자리 [자리수][행][깊이] int64, E [행][블록]). 고정소수점 비트 P = 8·자리수 − 3 (넷 29, 둘 13)."""
    x = np.asarray(x, f32)
    M, K = x.shape
    P = 8 * 자리수 - 3
    xb = x.reshape(M, K // 32, 32)
    m = np.abs(xb).max(2)
    e = np.frexp(m.astype(np.float64))[1] - 1                 # m = 가수 · 2^e, 가수 ∈ [0.5, 1) → ⌊log₂ m⌋ = e − 1
    if 자리수 == 1:
        # GeulPUv2 빠른 계약 F1(문서/2단계.md): m · 2^(6 − E) < 127.5 이면 E 를 하나 줄여 최댓값을 64 ~ 127 에 둔다(|n| ≤ 127).
        # m · 2^(6 − e) 는 2 의 거듭제곱을 곱한 것이라 fp64 에서 정확하다. 자르기 [−98, 100] 는 그 뒤.
        e = e - (np.ldexp(m.astype(np.float64), 6 - e) < 127.5).astype(e.dtype)
    E = np.where(m > 0, np.clip(e, -98, 100), -98).astype(np.int64)
    s = np.ldexp(f32(1), (P - E)).astype(f32)
    n = np.rint(xb * s[:, :, None]).astype(np.int64)          # 짧은실수 곱(2 의 거듭제곱 — 정확) 뒤 가까운 정수(같으면 짝수)
    assert np.abs(n).max() <= (127 if 자리수 == 1 else 2 ** (P + 1))
    D = []
    for _ in range(자리수 - 1):
        d = ((n + 128) & 255) - 128
        D.append(d)
        n = (n - d) >> 8
    D.append(n)
    assert np.abs(n).max() <= (127 if 자리수 == 1 else 64)
    return np.stack(D).reshape(자리수, M, K), E


def 행렬곱(x, q, d, 치우침, 자리수=4):
    """정수 블록 계약의 출력 [행][열]. q [깊이][열] 정수(Q8_0 의 q 또는 Q4_0 의 니블 − 8), d [블록][열] (반실수 값), 치우침 [열].
    자리수 4 (6단계) 또는 2 (8단계) — u 는 맨 위 자리부터 차례로 더한다: ((v₃ + v₂) + v₁) + v₀ · v₁ + v₀."""
    D, E = 자리로(x, 자리수)
    P = 8 * 자리수 - 3
    M, K = D.shape[1:]
    KB = K // 32
    N = q.shape[1]
    y = np.zeros((M, N), f32)
    q = np.asarray(q, np.int64)
    d = np.asarray(d, f32)
    for b in range(KB):
        qb = q[32 * b:32 * b + 32]
        v = [np.ldexp((D[j][:, 32 * b:32 * b + 32] @ qb).astype(f32), (8 * j + E[:, b] - P)[:, None]).astype(f32)
             for j in range(자리수)]
        u = v[자리수 - 1]
        for j in range(자리수 - 2, -1, -1):
            u = 더(u, v[j])
        y = fma32(u, np.broadcast_to(d[b][None, :], u.shape), y)
    return 더(y, np.asarray(치우침, f32)[None, :])


# ── 9단계 — 정수 KV 계약: 어텐션의 CPU 참조 (docs/17 §7 "9단계" 의 계약 그대로) ──────────────────────────────────────────
# q · k · v 는 자리 둘 활성값과 같은 바꾸기(자리로(…, 2) — 블록 32 칸, |n| ≤ 2¹⁴). 점수 · 가중합은 자리 짝 넷의 정확한 정수 합을
# 짧은실수로 반올림 하나(numpy 의 int64 → float32 가 RN). 지수는 적힌지수(아래 — 모든 연산이 IEEE 짧은실수라 GPU 와 비트가 같다).
# 상수는 짧은실수로 정확히 표현되는 십진수로 적는다(커널생성.py 의 적힌지수식과 같은 글자).
지수상수 = {"log2e": "1.44269502162933349609375", "C1": "0.693359375", "C2": "0.000212194441701285541058",
         "c5": "0.000198756912141107022762", "c4": "0.001398199936375021934509", "c3": "0.008333452045917510986328",
         "c2": "0.041665796190500259399414", "c1": "0.166666656732559204101562", "c0": "0.5",
         "밑": "-88.0", "끝": "-87.3000030517578125"}
_k = {n: f32(float(v)) for n, v in 지수상수.items()}


def 적힌지수(x):
    """적힌지수(x), x ≤ 0 (짧은실수 배열) — docs/17 9단계 2: n = 가까운정수(max(x, −88) · log₂e) (정확한 곱을 마법수로 반올림), r = x − n·C₁ + n·C₂ (곱해더하기 둘),
    y = ((((c₅·r + c₄)·r + c₃)·r + c₂)·r + c₁)·r + c₀ (곱해더하기 사슬), y = y·r² + r (곱해더하기), y = y + 1, 결과 = y · 2ⁿ (지수 비트에 n 을
    더한다 — 정확), x < −87.3 이면 0. 가까운정수는 같으면 짝수(cvt.rni)."""
    x = np.asarray(x, f32)
    xc = np.maximum(x, _k["밑"]).astype(f32)
    nf = 빼기(fma32(xc, _k["log2e"], f32(12582912.0)), f32(12582912.0))   # 정확한 곱의 가까운 정수(마법수 1.5·2²³)
    n = nf.astype(np.int32)
    r = fma32(nf, -_k["C1"], xc)
    r = fma32(nf, _k["C2"], r)
    z = 곱(r, r)
    y = fma32(_k["c5"], r, _k["c4"])
    for c in ("c3", "c2", "c1", "c0"):
        y = fma32(y, r, _k[c])
    y = fma32(y, z, r)
    y = 더(y, f32(1))
    bits = y.view(np.int32) + (n.astype(np.int32) << 23)
    return np.where(x < _k["끝"], f32(0), bits.view(f32)).astype(f32)


def e자리(ep):
    """e′ [R][32] (≥ 0, 짧은실수) → 블록(키 32 개)마다 E = ⌊log₂ max⌋ (0 이면 −98), n = 가까운정수(e′ · 2^(13 − E)) — 정확한 곱을 마법수
    2²³ + 128 을 더하는 곱해더하기로 반올림(커널과 같은 식; n + 128 이 나온다). 돌려줌: n [R][32] int64, E [R][1]."""
    m = ep.max(1, keepdims=True)
    E = np.where(m > 0, np.clip(np.frexp(m.astype(np.float64))[1] - 1, -98, 100), -98).astype(np.int64)
    s = np.ldexp(f32(1), (13 - E)).astype(f32)
    me = fma32(ep, np.broadcast_to(s, ep.shape), f32(8388736.0)).view(np.int32).astype(np.int64) - 1258291200
    n = me - 128
    assert n.min() >= 0 and n.max() <= 2 ** 14
    return n, E


# GeulPUv2 2b단계 — 빠른 어텐션 F1A(문서/2b단계.md): 이 글에 든 이름(q · k · v)의 바꾸기를 F1 의 자리 하나(자리로(x, 1))로 하고, 그 값
# n·2^(E−5) 를 자리 둘의 (128·n)·2^((E+1)−13) 로 둔다 — 같은 수이고 |128·n| ≤ 16,256 < 2¹⁴ 라 자리 둘 계약의 식 · 차례가 그대로 선다
# (에뮬레이션 정리). "" 이면 9 · 22단계의 계약 그대로. 커널생성 --어텐션한자리 KV 는 "kv", QKV 는 "qkv".
# GeulPUv2 ③b-1 — "kv8" · "v8" 은 8비트 KV(F1A′)의 에뮬레이션: 키 · 값(v8 은 값만)을 팔비트(아래)로 바꿨다가 되돌린 값을 자리 둘로(문서/긴문맥.md).
어텐션한자리 = ""
# GeulPUv2 ③b-2 — 8비트 KV 캐시(계약 F1A′, 계약.md 2.1): 참이면 어텐션의 키 · 값을 팔비트KV(아래)의 (n, s)로 두고, fp32 스케일 s 를
# 2^(E − 13) 자리에 쓴다. 커널생성 --KV8.
KV8 = False


def 팔비트(x):
    """GeulPUv2 ③b-1 — 8비트 KV(F1A′)의 에뮬레이션. x [행][깊이] fp32 → 블록(값 32 개)마다 m = max|x|, s = m / 127(반올림 하나), s > 0 이면
    y = 가까운정수(x / s) · s(|가까운정수| ≤ 127), 아니면 0 — 모두 규칙 R. 커널(생성머리128.gl 의 큰팔비트)과 같은 식."""
    x = 버림(np.asarray(x, f32))
    M, K = x.shape
    xb = x.reshape(M, K // 32, 32)
    s = np.broadcast_to(나눔(np.abs(xb).max(2, keepdims=True), f32(127.0)), xb.shape)
    양 = s > 0
    n = np.where(양, np.rint(나눔(xb, np.where(양, s, f32(1.0)))), f32(0.0)).astype(f32)
    assert np.abs(n).max() <= 127
    return np.where(양, 곱(n, s), f32(0.0)).astype(f32).reshape(M, K)


def 팔비트KV(x):
    """GeulPUv2 ③b-2 — 8비트 KV 캐시의 저장(계약 F1A′). x [행][깊이] fp32 → (n [행][깊이] int64, s [행][깊이/32] fp32): 블록(값 32 개)마다
    s = m / 127(m = max|x|, 반올림 하나), s > 0 이면 n = 가까운정수(x / s)(|n| ≤ 127), 아니면 0 — 모두 규칙 R. n · s 는 팔비트 와 같은 값."""
    x = 버림(np.asarray(x, f32))
    M, K = x.shape
    xb = x.reshape(M, K // 32, 32)
    s = 나눔(np.abs(xb).max(2), f32(127.0))
    양 = s > 0
    n = np.where(양[:, :, None], np.rint(나눔(xb, np.where(양, s, f32(1.0))[:, :, None])), f32(0.0)).astype(np.int64)
    assert np.abs(n).max() <= 127
    return n.reshape(M, K), s


def 어텐션자리로(x, 이름):
    """어텐션의 q · k · v(이름) 바꾸기 — (자리 [2][행][깊이] int64, E [행][블록]). 이름이 어텐션한자리 에 있으면 F1A(위) · 8비트 에뮬레이션(③b-1)."""
    if 이름 not in 어텐션한자리:
        return 자리로(x, 2)
    if "8" in 어텐션한자리:
        return 자리로(팔비트(x), 2)
    D1, E1 = 자리로(x, 1)
    n = D1[0] * 128
    d0 = ((n + 128) & 255) - 128
    return np.stack([d0, (n - d0) >> 8]), E1 + 1


def 거듭제곱(E):
    """2^(E − 13) 을 짧은실수로(정확 — 비트 (E + 114) << 23)."""
    return ((np.asarray(E, np.int64) + 114) << 23).astype(np.int32).view(f32)


def 점수눈금(hd):
    """점수의 눈금 — 머리 64 는 0.125(정확), 머리 128 은 짧은실수(1/√128)(가까운 반올림 — 22단계 계약). 점수 합 뒤에 곱 한 번."""
    return f32(0.125) if hd == 64 else f32(1.0 / np.sqrt(np.float64(hd)))


def _조각몫(nq, nk, nv, Pq, Pk, Pv, Rr, 시작, n, 눈금=None, 창=None, 편향=None, 범위=0, 선택=None):
    """행 Rr(위치 — 모두 시작 이상)의 키 조각 [시작, 시작 + 64) 몫 (m, l, o) — 9단계 계약의 1~4(점수 · 최댓값 · 적힌지수 · 합 · e′ 자리 ·
    가중합). 헤드 크기 hd = nq 의 열 수(64 · 128 — 블록 hd/32 개를 b 오름차순으로, 22단계). 8비트 KV(③b-2 — 계약 F1A′)면 nk · nv 가 8비트
    정수이고 Pk · Pv 가 fp32 스케일이라, 그 곱(점수의 곱 · FMA, e′)마다 반올림 하나 — 식과 차례는 같다.
    0.12.0 12-3b — 눈금: 점수 스케일(없으면 점수눈금(hd)). 헤드를 32 의 배수로 0 을 채웠을 때 실제 헤드 크기의 스케일을 준다.
    0.12.0 12-3h — 창: 슬라이딩 윈도(계약 4.12 — Gemma 4) — (행 위치 − 키 위치) ≥ 창 인 키도 가린다.
    0.24.0 24-2 — 값의 폭(nv 의 열 수)이 키와 다를 수 있다(계약 4.13 — MLA: 키 576 · 값 512). 점수는 키의 블록, 가중합은 값의 블록.
    0.25.0 25-1 — 편향(계약 4.15 — Inkling 2 의 상대 위치 편향): 이 헤드의 표 [n][범위] 가 있으면 점수의 눈금 곱 대신 s ← 곱해더하기(s, 눈금, β)
    (β = 편향[행][행 위치 − 키 위치] — 0 ≤ 거리 < 범위, 그 밖은 +0). 없으면 앞의 계약 그대로.
    0.26.0 26-1 — 선택(계약 4.16 — Qwen4 의 QSA): 행마다 고른 키 [n][n] bool 이 있으면 고르지 않은 키도 가린다(창과 같은 식)."""
    hd = nq.shape[1]
    hv = nv.shape[1]
    keys = np.arange(시작, min(시작 + 64, n))
    valid = keys[None, :] <= Rr[:, None]                         # [R][keys]
    if 창:
        valid &= (Rr[:, None] - keys[None, :]) < 창
    if 선택 is not None:                                          # 0.26.0 26-1 — 계약 4.16: QSA 가 고르지 않은 키
        valid &= np.asarray(선택, bool)[Rr][:, keys]
    # 1. 점수
    s = None
    for b in range(hd // 32):
        sl = slice(32 * b, 32 * b + 32)
        u = (nq[Rr][:, sl] @ nk[keys][:, sl].T).astype(f32)        # 정확한 정수 합 → 반올림 하나
        부분 = 곱(u, Pq[Rr, b][:, None])                            # 정확
        s = 곱(부분, Pk[keys, b][None, :]) if b == 0 else fma32(부분, np.broadcast_to(Pk[keys, b][None, :], 부분.shape), s)
    c = 점수눈금(hd) if 눈금 is None else f32(눈금)
    if 편향 is None:
        s = 곱(s, c)
    else:                                                           # 0.25.0 25-1 — 계약 4.15: 상대 위치 편향
        거리 = Rr[:, None] - keys[None, :]
        안 = (거리 >= 0) & (거리 < 범위)
        β = np.where(안, np.asarray(편향, f32)[Rr[:, None], np.clip(거리, 0, 범위 - 1)], f32(0)).astype(f32)
        s = fma32(s, np.broadcast_to(c, s.shape), β)
    s = np.where(valid, s, f32(-3.0e38)).astype(f32)
    # 2. 최댓값 · 지수
    m = s.max(1)
    e = np.where(valid, 적힌지수(빼기(s, m[:, None])), f32(0)).astype(f32)
    # 3. 합 — 2⁻²³ 눈금의 정수 합, 반올림 하나
    l = (np.rint((e * f32(8388608.0)).astype(f32)).astype(np.int64).sum(1).astype(f32) * f32(2.0 ** -23)).astype(f32)
    # 4. 가중합 — 값의 블록 b 마다 e′ = e · 2^(E_v − 13), 키 32 개 블록 j 마다 자리 둘
    o = np.zeros((len(Rr), hv), f32)
    for b in range(hv // 32):
        ep = 곱(e, Pv[keys, b][None, :])                            # 정확(2⁻¹²⁶ 아래로 작아지면 규칙 R 로 0) — 8비트 KV 는 반올림 하나
        uj = []
        for j in range(0, len(keys), 32):
            epj = np.zeros((len(Rr), 32), f32)
            epj[:, :min(32, len(keys) - j)] = ep[:, j:j + 32]
            ne, Ee = e자리(epj)                                     # [R][32] ∈ [0, 2¹⁴], [R][1]
            nvj = np.zeros((32, 32), np.int64)
            nvj[:min(32, len(keys) - j)] = nv[keys[j:j + 32]][:, 32 * b:32 * b + 32]
            uj.append(((ne @ nvj).astype(f32), 거듭제곱(Ee[:, 0])))
        if len(uj) == 1:
            uj.append((np.zeros_like(uj[0][0]), 거듭제곱(np.full(len(Rr), -98))))
        (u0, P0), (u1, P1) = uj
        o[:, 32 * b:32 * b + 32] = fma32(u1, P1[:, None], 곱(u0, P0[:, None]))
    return m, l, o


def _접기(M, L, O, m, l, o):
    """접기 한 걸음 — M′ = max(M, m), 가 = 적힌지수(M − M′), 나 = 적힌지수(m − M′), L′ = 곱해더하기(l, 나, L·가), O′ = 곱해더하기(o, 나, O·가)."""
    M2 = np.maximum(M, m)
    가 = 적힌지수(빼기(M, M2))
    나 = 적힌지수(빼기(m, M2))
    return M2, fma32(l, 나, 곱(L, 가)), fma32(o, 나[:, None], 곱(O, 가[:, None]))


def 어텐션(q, k, v, 조각=64, 묶음=16, 첫행=0, 눈금=None, 창=None, 편향=None, 범위=0, 싱크=None, 선택=None):
    """머리 하나의 어텐션(원인 가림, × 점수눈금(hd) — 머리 64 는 0.125) — 정수 KV 계약의 참조. q · k · v [n][hd] 짧은실수(hd 64 · 128) →
    출력 [n − 첫행][hd] 짧은실수(O / L).
    프롬프트 판(mma)과 생성 판(dp4a) 모두와 비트까지 같아야 한다(9a).
    접기(13단계 계약): 키 조각(위치 64)을 묶음(조각 `묶음` 개 = 위치 1024 — 묶음 g 는 위치 [1024g, 1024g + 1024))으로 나눠, 묶음 안에서
    조각을 차례로 접어 묶음의 (M_g, L_g, O_g) 를 만들고(묶음의 첫 조각이 처음 값), 묶음들을 차례로 같은 식으로 접는다(첫 묶음이 처음 값).
    위치 1024 까지는 묶음이 하나라 9~12단계의 한 층 접기와 같다. 묶음=None 이면 한 층(9~12단계 계약 — 견주기용).
    첫행: 이 행부터만 계산한다(긴 문맥의 짧은 덩이 대조 — 앞 행은 건너뛴다; 값은 모든 행을 계산할 때의 그 행과 같다).
    눈금: 0.12.0 12-3b — 점수 스케일(없으면 점수눈금(hd)) — 헤드를 32 의 배수로 0 을 채웠을 때 실제 헤드 크기의 fp32(1/√h).
    창: 0.12.0 12-3h — 슬라이딩 윈도(계약 4.12): (행 위치 − 키 위치) ≥ 창 인 키도 가린다. 행마다 그 행이 보는 키가 하나도 없는 조각 · 묶음은
    건너뛰고, 행이 보는 키가 있는 첫 조각 · 첫 묶음이 그 행의 처음 값이다(창이 없으면 언제나 묶음의 첫 조각 · 첫 묶음 — 앞의 계약 그대로).
    편향 · 범위: 0.25.0 25-1 — 이 헤드의 상대 위치 편향 표 [n][범위](계약 4.15 — _조각몫 의 점수). 싱크: 0.25.0 25-1 — 행마다 싱크 로짓 t [n]
    (계약 4.15 — 값이 0 인 키 하나): 묶음끼리의 접기의 처음 값이 (M, L, O) = (t, 1, 0) 이고, 모든 묶음(첫 묶음도)을 그 상태에 차례로 접는다.
    선택: 0.26.0 26-1 — 행마다 고른 키 [n][n] bool(계약 4.16 — Qwen4 의 QSA). 고르지 않은 키는 창 밖의 키와 같다 — 점수 · 최댓값 · 합 ·
    가중합에서 빠지고, 행이 고른 키가 없는 조각 · 묶음은 건너뛰며, 고른 키가 있는 첫 조각 · 첫 묶음이 그 행의 처음 값이다. 조각 · 묶음은
    키의 위치로 나눈 그대로다(고른 키만 모아 읽는 생성 커널도 이 차례로 접으면 같은 비트)."""
    if 선택 is not None:
        assert not F2 and not F16어텐션 and 창 is None and 편향 is None and 싱크 is None, "선택(QSA)은 정밀 모드의 어텐션만"
    if F2:                                                          # GeulPUv2 빠른 어텐션 F2(시험용)
        assert 편향 is None and 싱크 is None, "빠른 어텐션 F2 에는 편향 · 싱크가 없다"
        return 어텐션F2(q, k, v, 조각, 묶음, 첫행)
    if F16어텐션:                                                   # GeulPUv2 텐서 코어 어텐션(계약 2.3 — 계열 "H" · "A")
        assert 편향 is None and 싱크 is None and 창 is None and (눈금 is None or f32(눈금) == f32(1.0 / np.sqrt(128.0))), \
            "계약 2.3 에는 편향 · 싱크 · 창 · 다른 눈금이 없다(헤드 128 의 fp32(1/√128) 은 받는다 — 점수는 c′ 로)"
        return 어텐션F16(q, k, v, 조각, 묶음, 첫행, F16어텐션)
    q, k, v = (np.asarray(x, f32) for x in (q, k, v))
    n = q.shape[0]
    (Dq, Eq), (Dk, Ek), (Dv, Ev) = 어텐션자리로(q, "q"), 어텐션자리로(k, "k"), 어텐션자리로(v, "v")   # 2b단계 — F1A 면 에뮬레이션
    nq, nk, nv = (D[1] * 256 + D[0] for D in (Dq, Dk, Dv))          # [n][hd] int64
    Pq, Pk, Pv = 거듭제곱(Eq), 거듭제곱(Ek), 거듭제곱(Ev)              # [n][hd/32]
    if KV8:                                                          # ③b-2 — 키 · 값은 8비트 정수, fp32 스케일이 2^(E − 13) 자리에(계약 F1A′)
        (nk, Pk), (nv, Pv) = 팔비트KV(k), 팔비트KV(v)
    hd = v.shape[1]                                                 # 출력의 폭 = 값의 폭(0.24.0 24-2 — MLA 는 키 576 · 값 512)
    R_ = np.arange(첫행, n)
    M = np.zeros(len(R_), f32)
    L = np.zeros(len(R_), f32)
    O = np.zeros((len(R_), hd), f32)
    폭 = 조각 * 묶음 if 묶음 else n + 조각                              # 묶음 하나의 위치 수

    def 보임(R, a, b):
        """행 R 이 키 [a, b) 가운데 하나라도 보는가(원인 가림 · 창 · 선택)"""
        ok = R >= a
        if 창:
            ok &= (R - np.minimum(b - 1, R)) < 창
        if 선택 is not None:                                          # 0.26.0 26-1 — 계약 4.16: 고른 키가 있는 조각 · 묶음만
            ok &= np.asarray(선택, bool)[R][:, a:b].any(1)
        return ok
    처음 = np.ones(len(R_), bool)                                     # 아직 처음 값이 없는 행
    if 싱크 is not None:                                             # 0.25.0 25-1 — 계약 4.15: 싱크가 처음 값
        M = np.asarray(싱크, f32)[R_].copy()
        L = np.ones(len(R_), f32)
        처음[:] = False
    for g0 in range(0, n, 폭):
        g1 = min(g0 + 폭, n)
        selg = 보임(R_, g0, g1)                                       # 이 묶음에 보는 키가 있는 행
        if not selg.any():
            continue
        Rg = R_[selg]
        Mg = np.zeros(len(Rg), f32)
        Lg = np.zeros(len(Rg), f32)
        Og = np.zeros((len(Rg), hd), f32)
        처음g = np.ones(len(Rg), bool)
        for 시작 in range(g0, g1, 조각):
            sel = 보임(Rg, 시작, min(시작 + 조각, n))
            if not sel.any():
                continue
            m, l, o = _조각몫(nq, nk, nv, Pq, Pk, Pv, Rg[sel], 시작, n, 눈금, 창, 편향, 범위, 선택)
            idx = np.nonzero(sel)[0]
            첫 = 처음g[idx]                                          # 이 행이 보는 첫 조각 — 처음 값
            Mg[idx[첫]], Lg[idx[첫]], Og[idx[첫]] = m[첫], l[첫], o[첫]
            뒤 = idx[~첫]
            if len(뒤):
                Mg[뒤], Lg[뒤], Og[뒤] = _접기(Mg[뒤], Lg[뒤], Og[뒤], m[~첫], l[~첫], o[~첫])
            처음g[idx] = False
        gi = np.nonzero(selg)[0]
        첫 = 처음[gi]                                                # 이 행이 보는 첫 묶음 — 처음 값
        M[gi[첫]], L[gi[첫]], O[gi[첫]] = Mg[첫], Lg[첫], Og[첫]
        뒤 = gi[~첫]
        if len(뒤):
            M[뒤], L[뒤], O[뒤] = _접기(M[뒤], L[뒤], O[뒤], Mg[~첫], Lg[~첫], Og[~첫])
        처음[gi] = False
    return 나눔(O, L[:, None])


# ── GeulPUv2 빠른 어텐션 계약 F2(계약.md 2.2 — 문서/빠른어텐션.md): 8비트 KV(F1A′) 위에서 값 스케일을 헤드의 값 128 개마다 하나(V128),
#    확률 e′ 를 타일(키 64)마다 지수 하나의 16비트로(P16), 밑이 2 인 지수 함수와 점수 눈금 c · log₂e(X2), q 의 지수를 헤드마다 하나(Q1E).
#    참이면 어텐션 이 어텐션F2 로 간다(커널생성 --F2 — 머리 128) ──────────────────────────────────────────────────────────────────
F2 = False
F2B = False                                                    # 1.0.0 1-4 — F2B(qwen3 구조): F2 에서 Q1E 를 빼고 q 의 지수를 블록마다(F1A′ 와 같은 자리로) —
                                                               # 점수는 블록마다 u · 2^(E_q,b − 13) 의 사슬(8비트 KV 의 식), 끝의 곱은 점수눈금2 하나
지수2상수 =("0.001333355787210166454315185546875", "0.009618128649890422821044921875", "0.0555041097104549407958984375",
            "0.2402265071868896484375", "0.693147182464599609375")
_k2 = [f32(float(v)) for v in 지수2상수]
점수눈금2 = f32(0.1275174319744110107421875)                # fp32(fp32(1/√128) · fp32(log₂e)) — 0x3E0293EE


def 지수2(x):
    """F2 X2 — 2^x (x ≤ 0): xc = max(x, −126), t = xc + 1.5·2²³(가까운 정수로 반올림), r = xc − (t − 1.5·2²³)(정확 — r ∈ [−½, ½]),
    5차 다항식(곱해더하기 체인 — 지수2상수, 끝은 + 1), 결과의 비트 = p 의 비트 + (t 의 비트 ≪ 23)(2³² 의 나머지 — 지수에 n 을 더한다)."""
    x = np.asarray(x, f32)
    xc = np.maximum(x, f32(-126.0)).astype(f32)
    t = 더(xc, f32(12582912.0))
    r = 빼기(xc, 빼기(t, f32(12582912.0)))
    p = fma32(_k2[0], r, _k2[1])
    for c in _k2[2:]:
        p = fma32(p, r, c)
    p = fma32(p, r, f32(1.0))
    bits = (p.view(np.int32).astype(np.int64) + (t.view(np.int32).astype(np.int64) << 23)) & 0xFFFFFFFF
    return bits.astype(np.uint32).view(f32)


def 자리로머리(x, 자리수=2):
    """F2 Q1E — 자리로 와 같은 식이고 지수는 행마다 하나(값 hd 개의 최댓값). (자리 [자리수][행][hd] int64, E [행] int64)."""
    x = np.asarray(x, f32)
    P = 8 * 자리수 - 3
    m = np.abs(x).max(1)
    e = np.frexp(m.astype(np.float64))[1] - 1
    E = np.where(m > 0, np.clip(e, -98, 100), -98).astype(np.int64)
    s = np.ldexp(f32(1), (P - E)).astype(f32)
    n = np.rint(x * s[:, None]).astype(np.int64)
    assert np.abs(n).max() <= 2 ** (P + 1)
    D = []
    for _ in range(자리수 - 1):
        d = ((n + 128) & 255) - 128
        D.append(d)
        n = (n - d) >> 8
    D.append(n)
    return np.stack(D), E


def 팔비트KV머리(x):
    """F2 V128 — 팔비트KV 의 식을 값 hd 개(헤드 하나)마다 스케일 하나로. (n [행][hd] int64, s [행] fp32)."""
    x = 버림(np.asarray(x, f32))
    s = 나눔(np.abs(x).max(1), f32(127.0))
    양 = s > 0
    n = np.where(양[:, None], np.rint(나눔(x, np.where(양, s, f32(1.0))[:, None])), f32(0.0)).astype(np.int64)
    assert np.abs(n).max() <= 127
    return n, s


def _지수P(m):
    """F2 P16 — 행마다 타일의 e′ 최댓값 m → (E, s): 자리 둘의 규칙 E = ⌊log₂ m⌋([−98, 100] 로 자르고, m = 0 이면 −98), s = 2^(13 − E)."""
    e = np.frexp(m.astype(np.float64))[1] - 1
    E = np.where(m > 0, np.clip(e, -98, 100), -98).astype(np.int64)
    return E, np.ldexp(f32(1), (13 - E)).astype(f32)


def _조각몫F2(nq, nk, nv, Eq, Pk, sv, Rr, 시작, n):
    """F2 — 행 Rr 의 키 타일 [시작, 시작 + 64) 몫 (m, l, U, Pe): 점수 z = 블록 넷의 체인(첫 블록은 곱, 그다음 FMA — u_b 는 정확한 정수 합의
    fp32), s = z · qc(qc = fp32(2^(E_q − 13) · c′)), 최댓값 m, e = 지수2(s − m)(가린 키는 0), l 은 F1A′ 와 같은 정수 합, e′ = e · s_v(키마다
    하나), 행마다 e′ 최댓값의 지수 E 로 n = 가까운정수(e′ · 2^(13 − E)) ∈ [0, 2¹⁴], U_d = fp32(Σ_t n_t · v_t,d)(정확한 정수 합에 반올림
    하나), Pe = 2^(E − 13)."""
    hd = nq.shape[1]
    keys = np.arange(시작, min(시작 + 64, n))
    valid = keys[None, :] <= Rr[:, None]
    z = None
    for b in range(hd // 32):
        sl = slice(32 * b, 32 * b + 32)
        u = (nq[Rr][:, sl] @ nk[keys][:, sl].T).astype(f32)
        kb = np.broadcast_to(Pk[keys, b][None, :], u.shape)
        if F2B:                                                      # 1.0.0 1-4 — q 의 지수가 블록마다(곱은 정확 — 2 의 거듭제곱)
            u = 곱(u, 거듭제곱(Eq[Rr, b])[:, None])
        z = 곱(u, kb) if b == 0 else fma32(u, kb, z)
    if F2B:
        s = 곱(z, 점수눈금2)
    else:
        qc = 곱(거듭제곱(Eq[Rr]), 점수눈금2)
        s = 곱(z, qc[:, None])
    s = np.where(valid, s, f32(-3.0e38)).astype(f32)
    m = s.max(1)
    e = np.where(valid, 지수2(빼기(s, m[:, None])), f32(0)).astype(f32)
    l = (np.rint((e * f32(8388608.0)).astype(f32)).astype(np.int64).sum(1).astype(f32) * f32(2.0 ** -23)).astype(f32)
    ep = 곱(e, sv[keys][None, :])
    E, sP = _지수P(ep.max(1))
    ne = np.rint(ep.astype(np.float64) * sP.astype(np.float64)[:, None]).astype(np.int64)
    assert ne.min() >= 0 and ne.max() <= 2 ** 14
    U = (ne @ nv[keys]).astype(f32)
    return m, l, U, 거듭제곱(E)


def _접기2(M, L, O, m, l, o):
    """F2 — 그룹 병합(두 층의 둘째): _접기 와 같은 식, 지수는 지수2."""
    M2 = np.maximum(M, m)
    가 = 지수2(빼기(M, M2))
    나 = 지수2(빼기(m, M2))
    return M2, fma32(l, 나, 곱(L, 가)), fma32(o, 나[:, None], 곱(O, 가[:, None]))


def 어텐션F2(q, k, v, 조각=64, 묶음=16, 첫행=0):
    """F2 의 어텐션(머리 하나 — 머리 128, 8비트 KV) — 어텐션 과 같은 꼴. 그룹 안의 타일 병합은 커널의 식 그대로:
    첫 타일 O = fma(U, Pe, +0), 그다음 M′ = max(M, m), 가 = 지수2(M − M′), 나 = 지수2(m − M′), L′ = fma(l, 나, L · 가),
    O′ = fma(U, fp32(Pe · 나), O · 가). 그룹 사이는 _접기2. 출력 O / L."""
    q, k, v = (np.asarray(x, f32) for x in (q, k, v))
    n, hd = q.shape
    Dq, Eq = 자리로(q, 2) if F2B else 자리로머리(q, 2)              # 1.0.0 1-4 — F2B 는 q 의 지수를 블록마다
    nq = Dq[1] * 256 + Dq[0]
    nk, Pk = 팔비트KV(k)
    nv, sv = 팔비트KV머리(v)
    R_ = np.arange(첫행, n)
    M = np.zeros(len(R_), f32)
    L = np.zeros(len(R_), f32)
    O = np.zeros((len(R_), hd), f32)
    폭 = 조각 * 묶음
    for g0 in range(0, n, 폭):
        selg = R_ >= g0
        Mg = np.zeros(int(selg.sum()), f32)
        Lg = np.zeros(int(selg.sum()), f32)
        Og = np.zeros((int(selg.sum()), hd), f32)
        for 시작 in range(g0, min(g0 + 폭, n), 조각):
            sel = R_ >= 시작
            m, l, U, Pe = _조각몫F2(nq, nk, nv, Eq, Pk, sv, R_[sel], 시작, n)
            idx = np.nonzero(sel[selg])[0]
            if 시작 == g0:
                Mg[idx], Lg[idx], Og[idx] = m, l, fma32(U, Pe[:, None], f32(0))
            else:
                M2 = np.maximum(Mg[idx], m)
                가 = 지수2(빼기(Mg[idx], M2))
                나 = 지수2(빼기(m, M2))
                Lg[idx] = fma32(l, 나, 곱(Lg[idx], 가))
                Og[idx] = fma32(U, 곱(Pe, 나)[:, None], 곱(Og[idx], 가[:, None]))
                Mg[idx] = M2
        if g0 == 0:
            M[selg], L[selg], O[selg] = Mg, Lg, Og
        else:
            M[selg], L[selg], O[selg] = _접기2(M[selg], L[selg], O[selg], Mg, Lg, Og)
    return 나눔(O, L[:, None])


def 값캐시F2(v, 최대길이):
    """F2 의 값 캐시(헤드 하나): 바이트는 값캐시KV8 과 같은 배치(n 은 팔비트KV머리), 스케일 [최대길이][4] 는 헤드의 스케일 하나를 블록 넷의
    칸에 같은 값으로(커널의 배치 — 8비트 KV 와 같다)."""
    n8, s = 팔비트KV머리(np.asarray(v, f32))
    n, hd = n8.shape
    키 = np.zeros(32, np.int64)
    for h in range(2):
        for c in range(4):
            키[(2 * c + h) * 4:(2 * c + h) * 4 + 4] = [16 * h + 2 * c, 16 * h + 2 * c + 1, 16 * h + 8 + 2 * c, 16 * h + 8 + 2 * c + 1]
    Dp = np.zeros((최대길이, hd), np.int64)
    Dp[:n] = n8
    blk = Dp.reshape(최대길이 // 32, 32, hd)[:, 키, :]
    out = np.ascontiguousarray(blk.transpose(0, 2, 1)).astype(np.int8)
    sc = np.zeros((최대길이, hd // 32), f32)
    sc[:n] = s[:, None]
    return out, sc


def 낱말차례(바이트):
    """[…][32] 바이트(블록 하나) → [0 4 1 5 2 6 3 7] 낱말 차례의 [...][32] 바이트 (정수로 · 타일 판의 A 조각 배치)."""
    b = np.asarray(바이트).reshape(*np.asarray(바이트).shape[:-1], 8, 4)
    return b[..., [0, 4, 1, 5, 2, 6, 3, 7], :].reshape(np.asarray(바이트).shape)


def 키캐시(k, 최대길이):
    """머리 하나의 키 캐시 바이트 — [자리 2][최대길이][hd 바이트](위치 n 뒤는 0) 와 지수 [최대길이][hd/32] (E + 114, uint8). k [n][hd]
    (hd 64 · 128 — 22단계)."""
    D, E = 어텐션자리로(np.asarray(k, f32), "k")
    n, hd = D.shape[1], D.shape[2]
    out = np.zeros((2, 최대길이, hd), np.int8)
    out[:, :n] = 낱말차례(D.reshape(2, n, hd // 32, 32)).reshape(2, n, hd)
    ex = np.zeros((최대길이, hd // 32), np.uint8)
    ex[:n] = E + 114
    return out, ex


def 값캐시(v, 최대길이):
    """머리 하나의 값 캐시 바이트 — [키 블록 최대길이/32][자리 2][d hd][낱말 8][4 바이트]: 낱말 2c + h 의 바이트 i 는 키 16h + 2c + i (i < 2),
    16h + 8 + 2c + (i − 2) (i ≥ 2) 의 d 번째 자리. 지수 [최대길이][hd/32] (int8). v [n][hd] (hd 64 · 128 — 22단계)."""
    D, E = 어텐션자리로(np.asarray(v, f32), "v")
    n, hd = D.shape[1], D.shape[2]
    키 = np.zeros(32, np.int64)
    for h in range(2):
        for c in range(4):
            키[(2 * c + h) * 4:(2 * c + h) * 4 + 4] = [16 * h + 2 * c, 16 * h + 2 * c + 1, 16 * h + 8 + 2 * c, 16 * h + 8 + 2 * c + 1]
    Dp = np.zeros((2, 최대길이, hd), np.int64)
    Dp[:, :n] = D
    blk = Dp.reshape(2, 최대길이 // 32, 32, hd)[:, :, 키, :]                  # [자리][블록][자리 32 (낱말 차례)][d]
    out = np.ascontiguousarray(blk.transpose(1, 0, 3, 2)).astype(np.int8)    # [블록][자리][d][32 바이트]
    ex = np.zeros((최대길이, hd // 32), np.uint8)
    ex[:n] = E + 114
    return out, ex


def 키캐시KV8(k, 최대길이):
    """GeulPUv2 ③b-2 — 8비트 KV(계약 F1A′)의 키 캐시(헤드 하나): 바이트 [최대길이][hd](블록마다 32비트 워드 차례 — 키캐시 의 자리 하나, 위치
    n 뒤는 0)와 스케일 [최대길이][hd/32] fp32. k [n][hd]."""
    n8, s = 팔비트KV(np.asarray(k, f32))
    n, hd = n8.shape
    out = np.zeros((최대길이, hd), np.int8)
    out[:n] = 낱말차례(n8.reshape(n, hd // 32, 32)).reshape(n, hd)
    sc = np.zeros((최대길이, hd // 32), f32)
    sc[:n] = s
    return out, sc


def 값캐시KV8(v, 최대길이):
    """GeulPUv2 ③b-2 — 8비트 KV 의 값 캐시(헤드 하나): 바이트 [키 블록 최대길이/32][d hd][32 바이트](키의 차례는 값캐시 와 같다 — 그 자리
    하나)와 스케일 [최대길이][hd/32] fp32. v [n][hd]."""
    n8, s = 팔비트KV(np.asarray(v, f32))
    n, hd = n8.shape
    키 = np.zeros(32, np.int64)
    for h in range(2):
        for c in range(4):
            키[(2 * c + h) * 4:(2 * c + h) * 4 + 4] = [16 * h + 2 * c, 16 * h + 2 * c + 1, 16 * h + 8 + 2 * c, 16 * h + 8 + 2 * c + 1]
    Dp = np.zeros((최대길이, hd), np.int64)
    Dp[:n] = n8
    blk = Dp.reshape(최대길이 // 32, 32, hd)[:, 키, :]                         # [블록][키 32 (낱말 차례)][d]
    out = np.ascontiguousarray(blk.transpose(0, 2, 1)).astype(np.int8)      # [블록][d][32 바이트]
    sc = np.zeros((최대길이, hd // 32), f32)
    sc[:n] = s
    return out, sc


# ── 14단계 — Llama 계열 블록(Qwen2): RMSNorm · RoPE · SwiGLU · GQA (문서/14단계.md 의 계약) ──────────────────────────────────

def rms정규화(x, w, eps=1e-6):
    """RMSNorm (행마다, 너비 D) — 가닥 t (0 … 255)의 부분합 p_t = Σ_{c ≡ t (mod 256), c 오름차순} x_c · x_c (곱 · 합마다 반올림), p 를 128 부터
    반씩 접어(p_t ← p_t + p_{t+접기}) 합 S, r = 1 / 제곱근(S / D + eps) (IEEE 가까운 반올림, eps 는 짧은실수), y_c = (x_c · r) · w_c (반올림 둘).
    x [행][D] → y [행][D] (짧은실수)."""
    x = np.asarray(x, f32)
    R, D = x.shape
    p = np.zeros((R, 256), f32)
    with np.errstate(over="ignore"):                               # 넘치면 IEEE 대로 무한(GPU 와 같다)
        for c0 in range(0, D, 256):
            b = x[:, c0:c0 + 256]
            n = b.shape[1]
            p[:, :n] = 더(p[:, :n], 곱(b, b))
    접기 = 128
    while 접기 > 0:
        p[:, :접기] = 더(p[:, :접기], p[:, 접기:2 * 접기])
        접기 //= 2
    평균 = 나눔(p[:, 0], f32(D))
    r = 나눔(f32(1), 제곱근(더(평균, f32(eps))))
    return 곱(곱(x, r[:, None]), np.asarray(w, f32)[None, :])


def _십진파이():
    """π 를 지금 십진 문맥의 자리로(파이썬 decimal 문서의 recipe — 급수가 더 바뀌지 않을 때까지)."""
    import decimal
    c = decimal.getcontext()
    c.prec += 2
    three = decimal.Decimal(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    c.prec -= 2
    return +s


def _십진cos_sin(x):
    """(cos x, sin x) 를 지금 십진 문맥의 자리로 — x 를 2π 로 줄인 뒤 테일러 급수(decimal 문서의 recipe)."""
    import decimal
    c = decimal.getcontext()
    c.prec += 10
    두파이 = 2 * _십진파이()
    r = x - 두파이 * (x / 두파이).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)

    def 급수(첫, 처음):
        i, lasts, s, fact, num, sign = 첫, 0, 처음, 1, 처음, 1
        while s != lasts:
            lasts = s
            i += 2
            fact *= i * (i - 1)
            num *= r * r
            sign *= -1
            s += num / fact * sign
        return s
    co, si = 급수(0, decimal.Decimal(1)), 급수(1, r)
    c.prec -= 10
    return +co, +si


def _바른반올림32(값, 정밀식):
    """fp64 값들(배열)을 짧은실수로 — 값이 짧은실수 두 수의 한가운데에 아주 가까우면(fp64 의 오차로 반올림이 갈릴 수 있으면) 정밀식(i) 으로
    다시 구해(파이썬 decimal 80 자리) 바르게 반올림한다. 그래서 결과는 참값의 바른 반올림(libm 의 fp64 오차와 상관없다)."""
    import decimal
    v = np.asarray(값, np.float64)
    f = v.astype(f32)
    fd = f.astype(np.float64)
    아래 = np.where(fd <= v, f, np.nextafter(f, f32(-np.inf))).astype(np.float64)
    위 = np.where(fd <= v, np.nextafter(f, f32(np.inf)), f).astype(np.float64)
    가운데 = (아래 + 위) / 2
    위험 = np.abs(v - 가운데) <= 8 * np.spacing(np.abs(v))
    if 위험.any():
        out = f.reshape(-1).copy()
        lo32, hi32 = 아래.reshape(-1).astype(f32), 위.reshape(-1).astype(f32)
        with decimal.localcontext() as c:
            c.prec = 80
            for i in np.flatnonzero(위험.reshape(-1)):
                x = 정밀식(int(i))
                m = (decimal.Decimal(float(lo32[i])) + decimal.Decimal(float(hi32[i]))) / 2
                if x == m:                                       # 정확히 한가운데 — 가수의 끝 비트가 0 인 쪽
                    out[i] = lo32[i] if int(lo32[i:i + 1].view(np.int32)[0]) % 2 == 0 else hi32[i]
                else:
                    out[i] = lo32[i] if x < m else hi32[i]
        f = out.reshape(f.shape)
    return f


def 얀인자(hd, theta, 배, 원래=32768):
    """GeulPUv2 ③a — YaRN(계약 4.8): 짝 i 의 주파수 곱 g [hd/2] (fp64)와 표의 크기 m (fp64).
    경계(β) = hd · ln(L / (β · 2π)) / (2 · ln θ) — 아래 = ⌊경계(32)⌋, 위 = ⌈경계(1)⌉ 를 [0, hd − 1] 로(같으면 위 += 0.001),
    r_i = clamp((i − 아래) / (위 − 아래), 0, 1) (fp64 나누기), g_i = r_i / s + (1 − r_i) (fp64 연산 셋 — 이 차례),
    m = 0.1 · ln s + 1 (ln s 는 fp64 로 바르게 — decimal 60 자리, 곱 · 더하기는 fp64). 경계가 정수에 너무 가까우면 멈춘다."""
    import decimal
    import math
    with decimal.localcontext() as c:
        c.prec = 60
        두파이 = 2 * _십진파이()
        로그밑 = decimal.Decimal(repr(float(theta))).ln()

        def 경계(바퀴):
            return decimal.Decimal(hd) * (decimal.Decimal(원래) / (decimal.Decimal(바퀴) * 두파이)).ln() / (2 * 로그밑)
        e아래, e위 = 경계(32), 경계(1)
        assert abs(e아래 - e아래.to_integral_value()) > decimal.Decimal("1e-6") and abs(e위 - e위.to_integral_value()) > decimal.Decimal("1e-6"), \
            "YaRN 경계가 정수에 너무 가깝다"
        아래 = float(math.floor(e아래))
        위 = float(math.ceil(e위))
        lns = float(decimal.Decimal(배).ln())
    아래 = max(아래, 0.0)
    위 = min(위, float(hd - 1))
    if 위 == 아래:
        위 += 0.001
    s = float(배)
    g = np.empty(hd // 2, np.float64)
    for i in range(hd // 2):
        r = (float(i) - 아래) / (위 - 아래)
        r = min(max(r, 0.0), 1.0)
        g[i] = r / s + (1.0 - r)
    m = 0.1 * lns + 1.0
    return g, m


def rope표(최대길이, theta=1e6, hd=64, 인자=None, 얀=None):
    """RoPE 의 cos · sin 표 [위치][hd/2] (짧은실수) — θ_i = θ^(−2i/hd) 를 fp64 로 바르게 반올림(decimal 60 자리의 거듭제곱 → fp64), 각 = 위치 · θ_i
    (fp64 곱 — IEEE 반올림 하나), cos(각) · sin(각) 을 짧은실수로 바르게 반올림(정확한 값의 반올림 하나 — 플랫폼의 수학 함수와 상관없다).
    표준 라이브러리(decimal)만 쓴다 — 14단계의 처음 판(mpmath 50 자리)과 같은 표임을 위치 32768 까지 확인했다.
    39단계 — 인자(llama 의 `rope_freqs` — 짧은실수 hd/2 칸, 계약 4.7): θ′_i = θ_i / f_i(fp64 나눗셈 — IEEE 반올림 하나) 로 바꾼 뒤 그대로.
    GeulPUv2 ③a — 얀 = (배, 원래 길이)(계약 4.8): θ′_i = θ_i · g_i (fp64 곱 하나), 표 = 짧은실수(m · cos(각)) · 짧은실수(m · sin(각)) 를 바르게
    (m · cos 의 정확한 곱의 반올림 하나 — 경계에 가까우면 decimal 80 자리의 m · cos)."""
    import decimal
    with decimal.localcontext() as c:
        c.prec = 60
        inv = np.array([float(decimal.Decimal(repr(float(theta))) ** (decimal.Decimal(-2 * k) / decimal.Decimal(hd))) for k in range(hd // 2)],
                       np.float64)
    if 인자 is not None:
        f = np.asarray(인자, np.float32).astype(np.float64)
        assert f.shape == inv.shape and (f > 0).all(), "RoPE 늘이기 인자는 hd/2 칸의 양수여야 한다"
        inv = inv / f
    m = None
    if 얀 is not None:
        g, m = 얀인자(hd, theta, 얀[0], 얀[1])
        inv = inv * g
    각 = np.arange(최대길이, dtype=np.float64)[:, None] * inv[None, :]
    평 = 각.reshape(-1)
    if m is None:
        c_ = _바른반올림32(np.cos(각), lambda j: _십진cos_sin(decimal.Decimal(float(평[j])))[0])
        s_ = _바른반올림32(np.sin(각), lambda j: _십진cos_sin(decimal.Decimal(float(평[j])))[1])
        return c_, s_
    md = decimal.Decimal(m)                        # m 은 fp64 — Decimal 로 정확히
    c_ = _바른반올림32(m * np.cos(각), lambda j: md * _십진cos_sin(decimal.Decimal(float(평[j])))[0])
    s_ = _바른반올림32(m * np.sin(각), lambda j: md * _십진cos_sin(decimal.Decimal(float(평[j])))[1])
    return c_, s_


def rope(x, cos, sin, 위치):
    """RoPE(NeoX — 반쪽 돌리기) 를 머리 [n][hd] 에(hd 64 · 128, 반 = hd/2): i < 반 에서 x′_i = 곱해더하기(x_i, cos, −(x_{i+반} · sin)),
    x′_{i+반} = 곱해더하기(x_{i+반}, cos, x_i · sin) — cos · sin 은 표의 [위치][i] (표의 폭 = 반)."""
    x = np.asarray(x, f32)
    반 = x.shape[1] // 2
    c, s = cos[위치], sin[위치]                                      # [n][반]
    assert c.shape[1] == 반, "RoPE 표의 폭이 머리 크기의 반과 다르다"
    a, b = x[:, :반], x[:, 반:]
    return np.concatenate([fma32(a, c, -곱(b, s)), fma32(b, c, 곱(a, s))], 1).astype(f32)


def rope이웃(x, cos, sin, 위치):
    """0.24.0 24-2 — RoPE(NORM — 이웃 짝 (2i, 2i + 1), 계약 4.13 3)를 [n][R] 에: x′_(2i) = 곱해더하기(x_(2i), cos, −(x_(2i+1) · sin)),
    x′_(2i+1) = 곱해더하기(x_(2i+1), cos, x_(2i) · sin) — rope 와 같은 FMA 식에서 짝만 다르다. cos · sin 은 표의 [위치][i](표의 폭 = R/2)."""
    x = np.asarray(x, f32)
    반 = x.shape[1] // 2
    c, s = cos[위치], sin[위치]
    assert c.shape[1] == 반, "RoPE 표의 폭이 RoPE 차원의 반과 다르다"
    a, b = x[:, 0::2], x[:, 1::2]
    y = np.empty_like(x)
    y[:, 0::2] = fma32(a, c, -곱(b, s))
    y[:, 1::2] = fma32(b, c, 곱(a, s))
    return y


def 머리정규화(x, w, eps=1e-6, hd=128):
    """37단계 — 머리마다 Q · K 정규화(Qwen3 — 계약 4.6): x [n][머리 수 · hd] 의 머리마다(행 하나의 hd 칸) rms정규화 를 D = hd 로 —
    가닥 t < 128 에 칸 하나씩, 128 접기는 +0 이라 p_t = x_t · x_t 를 64 부터 반씩 접은 S, r = 1 / 제곱근(S / hd + eps), y = (x · r) · w.
    w 는 hd 칸(머리끼리 같은 무게). RoPE 앞에 q · k 에 — v 는 하지 않는다."""
    x = np.asarray(x, f32)
    n, A = x.shape
    assert A % hd == 0, (A, hd)
    return rms정규화(x.reshape(n * (A // hd), hd), w, eps).reshape(n, A)


def swiglu(g, u):
    """SwiGLU 의 h = silu(g) · u — e = 적힌지수(0 − |g|), s = g ≥ 0 이면 g / (1 + e), 아니면 (g · e) / (1 + e), h = s · u (연산마다 IEEE 반올림)."""
    g, u = np.asarray(g, f32), np.asarray(u, f32)
    e = 적힌지수(빼기(f32(0), np.abs(g)))
    d = 더(f32(1), e)
    s = np.where(버림(g) >= 0, 나눔(g, d), 나눔(곱(g, e), d)).astype(f32)
    return 곱(s, u)


def 행렬곱빠른(x, q, d, 치우침):
    """행렬곱(…, 자리수=2) 와 같은 값 — 블록 합 S_j 를 fp64 행렬곱으로(|S| ≤ 32 · 128 · 128 < 2⁵³ 라 정확한 정수) 구한다(큰 모양의 CPU 참조용)."""
    D, E = 자리로(x, 2)
    M, K = D.shape[1:]
    KB = K // 32
    N = q.shape[1]
    y = np.zeros((M, N), f32)
    qf = np.asarray(q, np.float64)
    d = np.asarray(d, f32)
    Df = D.astype(np.float64)
    for b in range(KB):
        qb = qf[32 * b:32 * b + 32]
        v = [np.ldexp((Df[j][:, 32 * b:32 * b + 32] @ qb).astype(f32), (8 * j + E[:, b] - 13)[:, None]).astype(f32) for j in range(2)]
        u = 더(v[1], v[0])
        y = fma32(u, np.broadcast_to(d[b][None, :], u.shape), y)
    return 더(y, np.asarray(치우침, f32)[None, :])


def 행렬곱블라스(x, qNK, dNK, 치우침, 일꾼=8, 칸한도=1 << 25, 자리수=2):
    """행렬곱(…, 자리수=2) 와 같은 값(22단계 — 7B 의 CPU 참조). 가중치는 GGUF 의 배치 그대로: qNK [N][K] int8, dNK [N][K/32] 짧은실수.
    블록 합 S_j 를 짧은실수 행렬곱(BLAS)으로 — |D_j| ≤ 128, |q| ≤ 128 이라 |S_j| ≤ 32 · 128 · 128 = 2¹⁹ 이고 부분합도 정수로 2²⁴ 아래라 어느
    순서로 더해도 정확하다. 블록들을 한 번의 묶음 행렬곱으로, 열을 덩이로 나눠 일꾼(스레드 — numpy 가 GIL 을 놓는다)에게. v_j = S_j · 2^(8j + E − 13)
    (정확), u = v₁ + v₀ (반올림 하나), y ← 곱해더하기(u, d, y) 를 블록 차례로 — 행렬곱 과 같은 식.
    33단계 — 자리수 1(같은 최적화의 대조 V1): u = v₀ = S₀ · 2^(E − 5) (정확), 나머지는 같다."""
    from concurrent.futures import ThreadPoolExecutor
    D, E = 자리로(np.asarray(x, f32), 자리수)
    P = 8 * 자리수 - 3
    M, K = D.shape[1:]
    KB = K // 32
    N = qNK.shape[0]
    Df = D.astype(f32).reshape(자리수, M, KB, 32).transpose(0, 2, 1, 3).copy()      # [자리수][KB][M][32]
    배 = [np.ldexp(f32(1), (8 * j + E - P)).astype(f32).T[:, :, None] for j in range(자리수)]   # [KB][M][1]
    덩이 = max(32, min(4096, 칸한도 // max(1, KB * M)) // 32 * 32)
    y = np.zeros((M, N), f32)

    def 열(n0):
        n1 = min(N, n0 + 덩이)
        qb = np.ascontiguousarray(np.asarray(qNK[n0:n1], f32).reshape(n1 - n0, KB, 32).transpose(1, 2, 0))   # [KB][32][n]
        if 자리수 == 1:
            u = (np.matmul(Df[0], qb) * 배[0]).astype(f32)
        else:
            u = (np.matmul(Df[1], qb) * 배[1] + np.matmul(Df[0], qb) * 배[0]).astype(f32)                   # [KB][M][n]
        db = np.asarray(dNK[n0:n1], f32).T                                                                     # [KB][n]
        yy = np.zeros((M, n1 - n0), f32)
        for b in range(KB):
            yy = fma32(u[b], np.broadcast_to(db[b][None, :], yy.shape), yy)
        y[:, n0:n1] = yy
    with ThreadPoolExecutor(일꾼) as ex:
        list(ex.map(열, range(0, N, 덩이)))
    return 더(y, np.asarray(치우침, f32)[None, :])


# ── 0.12.0 12-3b — 일반 경로: 16비트 블록 가중치(계약 1.3 — F16 · BF16 · F32) ─────────────────────────────────────────────────────
# 양자화하지 않은 가중치를 불러올 때 1 절의 활성값과 같은 16비트 형식(8비트 자리 둘)으로 바꾼다 — 손실은 이 바꿈 하나(블록 최댓값의 2⁻¹⁴
# 이하). 행렬곱은 블록마다 두 16비트 정수의 정확한 곱의 합 T 를 fp32 로 한 번 반올림하고(2 절의 점수와 같은 꼴), 블록 차례로 FMA 체인.

def 가중치16(w):
    """F16 · BF16 · F32 가중치 [N][K](fp32 값 — 파일의 값 그대로) → (n [N][K′] int64 — |n| ≤ 2¹⁴, E [N][K′/32] int64). 출력 행마다 깊이 32 칸
    블록으로 자리로(…, 2)와 같은 식: E = ⌊log₂ max|w|⌋ 를 [−98, 100] 로(최댓값 0 이면 −98), n = 가까운정수(w · 2^(13 − E))(같으면 짝수).
    K 가 32 의 배수가 아니면 0 을 채운다(K′ = ⌈K/32⌉ · 32 — 0 은 블록의 최댓값 · 합을 바꾸지 않는다)."""
    w = np.asarray(w, f32)
    N, K = w.shape
    if K % 32:
        w = np.concatenate([w, np.zeros((N, 32 - K % 32), f32)], 1)
    D, E = 자리로(w, 2)
    return D[1] * 256 + D[0], E


def 행렬곱16(x, wn, wE, 치우침, 자리수=2, 일꾼=8, 칸한도=1 << 24):
    """계약 1.3 의 출력 [행][열]. x [M][K] fp32(활성값), (wn, wE) = 가중치16(w), 치우침 [N]. 블록 b(깊이 32 칸)마다 T = Σ n_x · n_w(정확한
    정수 — 자리수 2 는 |T| ≤ 2³³, 1 은 < 2²⁶), u = fp32(T)(반올림 하나), 부분 = u · 2^(E_x − P)(2 의 거듭제곱 곱 — 정확, 규칙 R), y ← FMA(부분,
    2^(E_w − 13), y) 를 b 오름차순으로, 출력 = y + 치우침. P = 8 · 자리수 − 3(정밀 13 · 빠른 5). 정수 합은 fp64 행렬곱으로(정확 — < 2⁵³).
    열을 청크로 나눠 워커 스레드에(행렬곱블라스 와 같은 꼴 — 값은 같다)."""
    from concurrent.futures import ThreadPoolExecutor
    x = np.asarray(x, f32)
    M, K = x.shape
    Kp = wn.shape[1]
    if Kp != K:
        x = np.concatenate([x, np.zeros((M, Kp - K), f32)], 1)
    D, E = 자리로(x, 자리수)
    P = 8 * 자리수 - 3
    nx = (D[1] * 256 + D[0]) if 자리수 == 2 else D[0]
    KB = Kp // 32
    N = wn.shape[0]
    nxf = np.ascontiguousarray(nx.astype(np.float64).reshape(M, KB, 32).transpose(1, 0, 2))      # [KB][M][32]
    배x = np.ldexp(f32(1), E - P).astype(f32).T[:, :, None]                                       # [KB][M][1]
    청크 = max(32, min(4096, 칸한도 // max(1, KB * M)) // 32 * 32)
    y = np.zeros((M, N), f32)

    def 열(n0):
        n1 = min(N, n0 + 청크)
        wb = np.ascontiguousarray(np.asarray(wn[n0:n1], np.float64).reshape(n1 - n0, KB, 32).transpose(1, 2, 0))  # [KB][32][n]
        부분 = 곱(np.matmul(nxf, wb).astype(f32), 배x)                                           # [KB][M][n] — 정확한 정수 → 반올림 하나 → 2 의 거듭제곱
        배w = np.ldexp(f32(1), np.asarray(wE[n0:n1]) - 13).astype(f32).T                          # [KB][n]
        yy = np.zeros((M, n1 - n0), f32)
        for b in range(KB):
            yy = fma32(부분[b], np.broadcast_to(배w[b][None, :], yy.shape), yy)
        y[:, n0:n1] = yy
    with ThreadPoolExecutor(일꾼) as ex:
        list(ex.map(열, range(0, N, 청크)))
    return 더(y, np.asarray(치우침, f32)[None, :])


# ── GeulPUv2 BF16 행렬곱 B1 — 계약 1.4: BF16 텐서 코어(16비트 가중치의 빠른 모드, CUDA sm_80 이상 — 문서/BF16행렬곱.md) ─────────────────
# 선형층의 입력을 bf16 으로 바꾸고, 깊이 16 개씩의 묶음을 차례로 텐서 코어의 bf16 곱 · fp32 누적 명령 하나(MMA)로 더한다. MMA 의 셈은 GPU
# 계열의 것이다 — 공개 비트 모델 MMA-Sim(MIT, github.com/microsoft/MMA-Sim — arithmetic/fdpa.py 의 t_fdpa, nv_ptx/sim.py 의 매개변수):
# 곱(정확)과 c 를 가장 큰 지수에 맞춰 항마다 F 비트 아래를 0 쪽으로 자르고 정확히 더한 뒤 fp32 로 0 쪽(비정규수 그대로), −0 은 +0.
# 계열 H(Hopper · Blackwell — mma.sync · wgmma 같다): 곱 16 개를 한 번, F 25, 0 인 항의 지수 −133. 계열 A(Ampere · Ada): 곱 8 개씩 두 번(앞 번의
# 출력이 다음 번의 c), F 24, −132. 셈은 fp64 로 정확하다 — bf16 의 가수는 8 비트라 곱은 16 비트, 잘린 항은 F + 2 비트, 항 17 개의 합은 32 비트
# 안이고, 지수는 2 의 거듭제곱 곱이다.
BF16계열 = {"H": (16, 25, -133), "A": (8, 24, -132)}       # 계열 → (한 번에 더하는 곱의 수 L, 맞춤 비트 F, 0 인 항의 지수)


def BF16로(x):
    """계약 1.4 의 1: 짧은실수 → bf16 비트(uint16) — 가장 가까운 쪽, 같으면 짝수(cvt.rn.bf16x2.f32 — 비정규수 그대로). 넘치면 무한이다(활성값에는
    오지 않는다). NaN 은 받지 않는다."""
    u = np.ascontiguousarray(x, f32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16값(u):
    """bf16 비트 → fp64 값(정확)."""
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f16값(u):
    """F16 비트 → fp64 값(정확 — 비정규수 그대로)."""
    return np.ascontiguousarray(u, np.uint16).view(np.float16).astype(np.float64)


def _맞춤(x, 아래=-126):
    """fp64 값(bf16 · F16 · fp32 에서 온 것) → (s, e): x = s · 2^e — 정규수는 s ∈ [1, 2), 비정규수는 e = 아래 · s < 1, 0 은 s = 0 · e = 아래
    (MMA-Sim 의 frexp_and_normalize — bf16 · fp32 의 비정규 지수 −126, F16 은 −14 — 계약 2.3 의 2)."""
    s, e = np.frexp(x)
    s = s * 2.0
    e = e.astype(np.int64) - 1
    작음 = e < 아래
    s = np.where(작음, np.ldexp(s, np.where(작음, e - 아래, 0).astype(np.int32)), s)
    e = np.where(작음 | (s == 0.0), 아래, e)
    return s, e


def _텐서한번(a, b, c, F, e0, 아래=-126):
    """MMA 의 한 번(계약 1.4 의 3): a · b [..., L] fp64(bf16 · F16 값 — 비정규 지수 아래), c [...] fp64(fp32 값) → fp32 [...]."""
    sa, ea = _맞춤(a, 아래)
    sb, eb = _맞춤(b, 아래)
    sc, ec = _맞춤(c)
    s = np.concatenate([sa * sb, sc[..., None]], -1)                        # 곱의 s 는 [1, 4) 그대로(다시 맞추지 않는다)
    e = np.concatenate([ea + eb, ec[..., None]], -1)
    e = np.where(s == 0.0, e0, e)
    em = e.max(-1)
    합 = (np.trunc(np.ldexp(s, (e - em[..., None] + F).astype(np.int32))) * 2.0 ** -F).sum(-1)   # 항마다 2^(em − F) 단위로 0 쪽 — 합은 정확
    s2, e2 = _맞춤(np.ldexp(합, em.astype(np.int32)))
    y = np.ldexp(np.trunc(np.ldexp(s2, 23)), (e2 - 23).astype(np.int32))                       # fp32 로 0 쪽(가수 23 비트 — 비정규수는 2⁻¹⁴⁹ 단위)
    with np.errstate(over="ignore"):
        return y.astype(f32) + f32(0)                                     # −0 → +0


def 텐서곱합(a, b, c, 계열="H", 형식="bf16"):
    """MMA 한 번(묶음 16 — m16n8k16 · m64nNk16 의 출력 칸 하나): a · b [..., 16] bf16 비트(형식 "f16" 이면 F16 비트 — 계약 2.3), c [...] fp32
    → fp32 [...]. 계열 H 는 곱 16 개를 한 번, A 는 8 개씩 두 번."""
    L, F, e0 = BF16계열[계열]
    if 형식 == "f16":
        av, bv, 아래 = f16값(a), f16값(b), -14
    else:
        av, bv, 아래 = bf16값(a), bf16값(b), -126
    c = np.asarray(c, f32)
    for i in range(0, 16, L):
        c = _텐서한번(av[..., i:i + L], bv[..., i:i + L], c.astype(np.float64), F, e0, 아래)
    return c


def 행렬곱BF16(x, w, 치우침, 계열="H", 칸한도=1 << 21):
    """계약 1.4 의 선형층: x [M][K] 짧은실수(활성값), w [N][K] bf16 비트(파일의 값), 치우침 [N] → [M][N]. 출력 칸마다 c = +0 에서 깊이의 묶음 j
    (16 개씩)를 차례로 c ← 텐서곱합(x 의 묶음 j, w 의 묶음 j, c), 출력 = 더(c, 치우침)(규칙 R). K 가 16 의 배수가 아니면 0 을 채운다(0 은
    어느 계열에서도 합을 바꾸지 않는다). 칸 하나의 셈은 그 행과 그 열만 본다 — 열을 청크로 나눠도 같은 값."""
    xb = BF16로(np.asarray(x, f32))
    w = np.asarray(w, np.uint16)
    M, K = xb.shape
    N = w.shape[0]
    if K % 16:
        xb = np.concatenate([xb, np.zeros((M, 16 - K % 16), np.uint16)], 1)
        w = np.concatenate([w, np.zeros((N, 16 - K % 16), np.uint16)], 1)
    KB = xb.shape[1] // 16
    청크 = max(1, 칸한도 // max(1, M * 16))
    y = np.zeros((M, N), f32)
    for n0 in range(0, N, 청크):
        n1 = min(N, n0 + 청크)
        c = np.zeros((M, n1 - n0), f32)
        for j in range(KB):
            a = np.broadcast_to(xb[:, None, 16 * j:16 * j + 16], (M, n1 - n0, 16))
            b = np.broadcast_to(w[None, n0:n1, 16 * j:16 * j + 16], (M, n1 - n0, 16))
            c = 텐서곱합(a, b, c, 계열)
        y[:, n0:n1] = c
    return 더(y, np.asarray(치우침, f32)[None, :])


# B2-3 — 행렬곱BF16 의 빠른 판(같은 값 — 시험/계약자체.py 의 15 가 비트까지 견준다). 셈의 차례만 다르다: 지수를 bf16 · fp32 비트에서 한 번만 읽고
# (_맞춤 의 e 와 같다 — 정규수는 지수 칸 − 127, 비정규수 · 0 은 −126), 항 v = a · b(fp64 로 정확)를 2^(F − em) 에 곱해 0 쪽으로 자른다
# (_텐서한번 의 trunc(s · 2^(e − em + F)) 와 같은 수). 열 덩이를 스레드로 나눈다(numpy 는 큰 배열의 셈 동안 GIL 을 놓는다).
def _지수16(u):
    E = (np.asarray(u, np.uint16) >> 7) & 0xFF
    return np.where(E == 0, -126, E.astype(np.int32) - 127).astype(np.int32)


def _지수32(c):
    E = (np.ascontiguousarray(c, f32).view(np.uint32) >> 23) & 0xFF
    return np.where(E == 0, -126, E.astype(np.int32) - 127).astype(np.int32)


def _텐서한번빠른(av, ae, bv, be, c, F, e0):
    """_텐서한번 과 같은 값: av · ae [M][L](bf16 값 fp64 · 지수), bv · be [Nc][L], c [M][Nc] fp32 → fp32 [M][Nc]."""
    T = av[:, None, :] * bv[None, :, :]
    E = ae[:, None, :] + be[None, :, :]
    E[T == 0.0] = e0
    cv = c.astype(np.float64)
    Ec = _지수32(c)
    Ec[cv == 0.0] = e0
    em = np.maximum(E.max(-1), Ec)
    sc = np.ldexp(1.0, (F - em).astype(np.int32))
    T *= sc[..., None]
    np.trunc(T, out=T)
    합 = T.sum(-1) + np.trunc(cv * sc)
    s2, e2 = _맞춤(np.ldexp(합, (em - F).astype(np.int32)))
    y = np.ldexp(np.trunc(np.ldexp(s2, 23)), (e2 - 23).astype(np.int32))
    with np.errstate(over="ignore"):
        return y.astype(f32) + f32(0)


def 행렬곱BF16빠른(x, w, 치우침, 계열="H", 일꾼=8, 열덩이=256):
    """행렬곱BF16 과 같은 값(비트까지)의 빠른 판 — 열 덩이(열덩이 개)마다 스레드 하나(일꾼 개). 8B 모델의 CPU 참조(시험/참조7B.py --BF16)용."""
    from concurrent.futures import ThreadPoolExecutor
    L, F, e0 = BF16계열[계열]
    xb = BF16로(np.asarray(x, f32))
    w = np.asarray(w, np.uint16)
    M, K = xb.shape
    N = w.shape[0]
    if K % 16:
        xb = np.concatenate([xb, np.zeros((M, 16 - K % 16), np.uint16)], 1)
        w = np.concatenate([w, np.zeros((N, 16 - K % 16), np.uint16)], 1)
    K16 = xb.shape[1]
    xv, xe = bf16값(xb), _지수16(xb)
    y = np.zeros((M, N), f32)

    def 덩이(n0):
        n1 = min(N, n0 + 열덩이)
        wv, we = bf16값(w[n0:n1]), _지수16(w[n0:n1])
        c = np.zeros((M, n1 - n0), f32)
        for i in range(0, K16, L):
            c = _텐서한번빠른(xv[:, i:i + L], xe[:, i:i + L], wv[:, i:i + L], we[:, i:i + L], c, F, e0)
        y[:, n0:n1] = c

    with ThreadPoolExecutor(max(1, 일꾼)) as ex:
        list(ex.map(덩이, range(0, N, 열덩이)))
    return 더(y, np.asarray(치우침, f32)[None, :])


# ── GeulPUv2 텐서 코어 어텐션 A1 — 계약 2.3: 16비트 파일의 빠른 모드(계약 1.4 의 선형층)에서 어텐션(헤드 크기 128)을 텐서 코어의 F16 곱 ·
#    fp32 누적으로(문서/텐서코어어텐션.md). 질의 · 키 · 값 · 확률 P 를 F16 으로, 점수와 가중합은 묶음 16 의 MMA 사슬(1.4 의 3 — F16 피연산자의
#    비정규 지수 −14), 지수2 · 정수 합 l · 병합은 2.2 그대로(P = 1). 전역 F16어텐션 이 "H" · "A"(계열)이면 어텐션 이 어텐션F16 으로 간다.
F16어텐션 = None


def F16로(x):
    """계약 2.3 의 1: 짧은실수 → F16 비트(uint16) — 가장 가까운 쪽, 같으면 짝수(cvt.rn.f16.f32 — F16 의 비정규수 그대로, 짧은실수의
    비정규수는 0 쪽으로 사라진다). 넘치면(|x| ≥ 65,520) 무한 — 엔진은 오류 칸에 표시한다(F16넘침). NaN 은 받지 않는다."""
    with np.errstate(over="ignore"):
        return np.asarray(x, f32).astype(np.float16).view(np.uint16)


def F16넘침(x):
    """계약 2.3 의 1: F16 으로 바꾸면 무한이 되는 유한한 값의 수(모듈의 오류 칸 비트 4 — 0 이어야 계약 안이다)."""
    x = np.asarray(x, f32)
    with np.errstate(over="ignore"):
        return int(np.count_nonzero(np.isfinite(x) & np.isinf(x.astype(np.float16))))


def _조각몫F16(qb, kb, vb, Rr, 시작, n, 계열):
    """계약 2.3 의 3 ~ 5 — 행 Rr(위치 — 모두 시작 이상)의 키 타일 [시작, 시작 + 64) 몫 (m, l, U). qb · kb · vb [n][128] F16 비트.
    점수: 칸마다 c = +0 에서 깊이 16 개씩 j = 0 … 7 차례로 c ← MMA(q_j, k_j, c), s = c · c′(점수눈금2), 가린 키 −3 × 10³⁸. m = max s,
    e = 지수2(s − m)(가린 키 0), l = 2 절 3 의 정수 합, P = F16(e). 가중합: 칸(행, d)마다 U = +0 에서 키 16 개씩 i = 0 … 3 차례로
    U ← MMA(P_i, v_i,d, U) — 가린 키 · 글 밖의 키는 P = 0(글 밖의 값은 0 으로 채운다)."""
    hd = qb.shape[1]
    keys = np.arange(시작, min(시작 + 64, n))
    R, K = len(Rr), len(keys)
    valid = keys[None, :] <= Rr[:, None]
    c = np.zeros((R, K), f32)
    qr, kr = qb[Rr], kb[keys]
    for j in range(hd // 16):
        sl = slice(16 * j, 16 * j + 16)
        c = 텐서곱합(np.broadcast_to(qr[:, None, sl], (R, K, 16)), np.broadcast_to(kr[None, :, sl], (R, K, 16)), c, 계열, "f16")
    s = np.where(valid, 곱(c, 점수눈금2), f32(-3.0e38)).astype(f32)
    m = s.max(1)
    e = np.where(valid, 지수2(빼기(s, m[:, None])), f32(0)).astype(f32)
    l = (np.rint((e * f32(8388608.0)).astype(f32)).astype(np.int64).sum(1).astype(f32) * f32(2.0 ** -23)).astype(f32)
    P = np.zeros((R, 64), np.uint16)
    P[:, :K] = F16로(e)
    vt = np.zeros((hd, 64), np.uint16)
    vt[:, :K] = vb[keys].T
    U = np.zeros((R, hd), f32)
    for i in range(4):
        sl = slice(16 * i, 16 * i + 16)
        U = 텐서곱합(np.broadcast_to(P[:, None, sl], (R, hd, 16)), np.broadcast_to(vt[None, :, sl], (R, hd, 16)), U, 계열, "f16")
    return m, l, U


def 어텐션F16(q, k, v, 조각=64, 묶음=16, 첫행=0, 계열="H", 행들=None):
    """계약 2.3 의 어텐션(머리 하나 — 헤드 크기 128) — 어텐션F2 와 같은 꼴. q · k · v [n][128] 짧은실수(RoPE 뒤) → 출력 [n − 첫행][128]
    짧은실수(O / L). 그룹 안의 타일 병합: 첫 타일 (M, L, O) = (m, l, U), 그다음 M′ = max(M, m), 가 = 지수2(M − M′), 나 = 지수2(m − M′),
    L′ = fma(l, 나, L · 가), O′ = fma(U, 나, O · 가). 그룹 사이는 _접기2. 첫행: 이 행부터만(값은 모든 행을 셈할 때의 그 행과 같다).
    행들(A3-1 — 오름차순 위치의 목록): 주면 첫행 대신 그 행들만 — 출력 [len(행들)][128](행마다의 셈은 같다 — 긴 글의 커널 대조를 몇 행으로)."""
    q, k, v = (np.asarray(x, f32) for x in (q, k, v))
    n, hd = q.shape
    assert hd == 128, "계약 2.3 은 헤드 크기 128"
    qb, kb, vb = F16로(q), F16로(k), F16로(v)
    R_ = np.arange(첫행, n) if 행들 is None else np.asarray(행들, np.int64)
    assert (np.diff(R_) > 0).all() and (R_ < n).all()
    M = np.zeros(len(R_), f32)
    L = np.zeros(len(R_), f32)
    O = np.zeros((len(R_), hd), f32)
    폭 = 조각 * 묶음
    for g0 in range(0, n, 폭):
        selg = R_ >= g0
        if not selg.any():
            continue
        Mg = np.zeros(int(selg.sum()), f32)
        Lg = np.zeros(int(selg.sum()), f32)
        Og = np.zeros((int(selg.sum()), hd), f32)
        for 시작 in range(g0, min(g0 + 폭, n), 조각):
            sel = R_ >= 시작
            if not sel.any():
                continue
            m, l, U = _조각몫F16(qb, kb, vb, R_[sel], 시작, n, 계열)
            idx = np.nonzero(sel[selg])[0]
            if 시작 == g0:
                Mg[idx], Lg[idx], Og[idx] = m, l, U
            else:
                M2 = np.maximum(Mg[idx], m)
                가 = 지수2(빼기(Mg[idx], M2))
                나 = 지수2(빼기(m, M2))
                Lg[idx] = fma32(l, 나, 곱(Lg[idx], 가))
                Og[idx] = fma32(U, 나[:, None], 곱(Og[idx], 가[:, None]))
                Mg[idx] = M2
        if g0 == 0:
            M[selg], L[selg], O[selg] = Mg, Lg, Og
        else:
            M[selg], L[selg], O[selg] = _접기2(M[selg], L[selg], O[selg], Mg, Lg, Og)
    return 나눔(O, L[:, None])


def qwen2_앞으로(W, 설정, ids, cos, sin, 첫위치=0, 캐시=None, 묶음=16, 끝행=None):
    """정수 계약의 Qwen2 앞으로 — 토큰 ids(위치 첫위치 …)의 모든 행 로짓 [n][어휘] (짧은실수). W: 이름 → 정수 가중치 (q [K][N] 정수, d [KB][N]
    짧은실수) 또는 짧은실수 배열 — embed(q [어휘][D], d [어휘][D/32] — 행 = 토큰), head(q [D][어휘], d [D/32][어휘]), 층 l 의 wq · wk · wv · wo ·
    wg · wu · wd (q [K][N], d [K/32][N]) 와 bq · bk · bv,
    n1 · n2 · norm. 캐시(사전, 없으면 새로): 층마다 k · v (RoPE 뒤 짧은실수 [위치][KV머리][hd]) — 이어 계산(대화)을 위해 첫위치 앞의 키 · 값을 담는다.
    머리 크기 hd = wq 의 열 수 / 머리 수 (cos · sin 표의 폭은 hd/2 — rope표(…, hd=hd)). GeulPUv2 1.0.0 1-6a — 질의 폭(머리 수 · hd)은
    너비 D 와 다를 수 있다(wo 의 깊이가 질의 폭).
    끝행: 로짓을 마지막 끝행 행만(긴 열의 CPU 시간 — 행마다의 값은 같다)."""
    NH, NKV, NL = 설정["머리"], 설정["KV머리"], 설정["층"]
    eps = 설정["eps"]
    ids = np.asarray(ids)
    n = len(ids)
    eq, ed = W["embed"]                                           # q [어휘][D] 정수, d [어휘][D/32] 짧은실수
    x = 곱(eq[ids].astype(f32), np.repeat(ed[ids], 32, axis=1))                # 임베딩: q · d (정확)
    위치 = np.arange(첫위치, 첫위치 + n)
    캐시 = {} if 캐시 is None else 캐시
    G = NH // NKV
    hd = W["0.wq"][0].shape[1] // NH                               # 머리 크기(0.5B 64, 7B 128) — 질의 폭 / 머리 수
    for l in range(NL):
        h = rms정규화(x, W[f"{l}.n1"], eps)
        q = 행렬곱빠른(h, *W[f"{l}.wq"], W[f"{l}.bq"])
        k = 행렬곱빠른(h, *W[f"{l}.wk"], W[f"{l}.bk"])
        v = 행렬곱빠른(h, *W[f"{l}.wv"], W[f"{l}.bv"])
        q = np.stack([rope(q[:, hd * a:hd * a + hd], cos, sin, 위치) for a in range(NH)], 1)       # [n][NH][hd]
        k = np.stack([rope(k[:, hd * a:hd * a + hd], cos, sin, 위치) for a in range(NKV)], 1)
        v = v.reshape(n, NKV, hd)
        if l in 캐시:
            k = np.concatenate([캐시[l][0], k], 0)
            v = np.concatenate([캐시[l][1], v], 0)
        캐시[l] = (k, v)
        y = np.concatenate([어텐션(np.concatenate([np.zeros((첫위치, hd), f32), q[:, a]], 0), k[:, a // G], v[:, a // G], 묶음=묶음, 첫행=첫위치)
                            for a in range(NH)], 1)
        x = 더(x, 행렬곱빠른(y, *W[f"{l}.wo"], np.zeros(y.shape[1], f32)))
        h = rms정규화(x, W[f"{l}.n2"], eps)
        g = 행렬곱빠른(h, *W[f"{l}.wg"], np.zeros(W[f"{l}.wg"][0].shape[1], f32))
        u = 행렬곱빠른(h, *W[f"{l}.wu"], np.zeros(W[f"{l}.wu"][0].shape[1], f32))
        f = swiglu(g, u)
        x = 더(x, 행렬곱빠른(f, *W[f"{l}.wd"], np.zeros(x.shape[1], f32)))
    h = rms정규화(x if 끝행 is None else x[-끝행:], W["norm"], eps)
    hq, hd_ = W["head"]
    return 행렬곱빠른(h, hq, hd_, np.zeros(hq.shape[1], f32))


# ── 26단계 — k-양자화(Q4_K · Q5_K · Q6_K): 파일의 정수 · 척도 그대로 (문서/계약.md 1절) ──────────────────────────────────────────
# 가중치 하나 = (형식, q [N][K] int8, a [N][K/L] 짧은실수, b [N][K/32] 짧은실수 또는 None). L 은 아래블록의 칸(Q4_K · Q5_K 32, Q6_K 16).
# Q4_K · Q5_K: 슈퍼블록 256 = 아래블록 여덟, 반실수 d · m, 아래블록마다 6비트 s_j · t_j (llama.cpp 의 get_scale_min_k4), q ∈ [0, 15] · [0, 31],
#   a_j = d · s_j, b_j = m · t_j. Q6_K: 아래블록 열여섯, 반실수 d, 부호 있는 8비트 s_k, q = 6비트 − 32 ∈ [−32, 31], a_k = d · s_k.
# a · b 는 반실수(가수 11 비트) × 작은 정수(8 비트 안)라 짧은실수로 정확하다.

def _척최소K(sc):
    """Q4_K · Q5_K 의 척도 바이트 12 개 [..., 12] → (s [..., 8], t [..., 8]) — get_scale_min_k4 와 같다."""
    sc = np.asarray(sc).astype(np.int64)
    s = np.empty(sc.shape[:-1] + (8,), np.int64)
    t = np.empty_like(s)
    s[..., :4] = sc[..., 0:4] & 63
    t[..., :4] = sc[..., 4:8] & 63
    s[..., 4:] = (sc[..., 8:12] & 15) | ((sc[..., 0:4] >> 6) << 4)
    t[..., 4:] = (sc[..., 8:12] >> 4) | ((sc[..., 4:8] >> 6) << 4)
    return s, t


IQ4코드북 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)   # llama.cpp 의 kvalues_iq4nl


def 풀기Q5_0(raw, N, K):
    """0.24.0 24-2 — Q5_0(계약 1 절의 Q5_0): 블록 32 = fp16 스케일 d · 높은 비트 32 개(4 바이트, 작은 끝) · 니블 16 바이트 →
    q [N][K] int8 = (니블 | 높은 비트 · 16) − 16 ∈ [−16, 15](칸 j < 16 은 니블의 아래 4 비트와 높은 비트 j, j ≥ 16 은 위 4 비트와 높은 비트 j —
    llama.cpp 의 dequantize_row_q5_0), d [N][K/32] fp32. 값 q · d 는 Q8_0 의 식 그대로."""
    bl = np.asarray(raw, np.uint8).reshape(N, K // 32, 22)
    d = np.ascontiguousarray(bl[:, :, :2]).view(np.float16).reshape(N, K // 32).astype(f32)
    qh = np.ascontiguousarray(bl[:, :, 2:6]).view("<u4").reshape(N, K // 32, 1).astype(np.int64)
    qs = bl[:, :, 6:].astype(np.int64)
    j = np.arange(16)
    lo = (qs & 15) | (((qh >> j) & 1) << 4)
    hi = (qs >> 4) | (((qh >> (j + 16)) & 1) << 4)
    return (np.concatenate([lo, hi], 2) - 16).astype(np.int8).reshape(N, K), d


def 풀기K(t, raw, N, K):
    """GGUF k-양자화 텐서(타입 12 Q4_K · 13 Q5_K · 14 Q6_K, 날 바이트 — 행 N 개, 행마다 깊이 K) → (형식, q, a, b) (위의 꼴).
    GeulPUv2 1.0.0 1-6c — 타입 23 IQ4_XS(슈퍼블록 256 = 136 바이트: 반실수 d, scales_h 16비트, scales_l 4 바이트, 니블 128 바이트):
    아래블록 j(32 칸)의 6비트 척도 ls_j = (scales_l[j/2] 의 니블 j%2) | (scales_h 의 비트 2j · 2j+1) << 4, a_j = d · (ls_j − 32)
    (반실수 × 6비트 정수 — 짧은실수로 정확), 칸 i < 16 은 qs[16j + i] 의 아래 니블, 16 + i 는 위 니블의 번호 → q = 코드북[번호] (int8)."""
    if t == 7:                                                  # Q5_1 — Q5_K 의 사슬에서 b = −m
        bl = np.asarray(raw, np.uint8).reshape(N, K // 32, 24)
        dm = bl[:, :, :4].copy().view("<f2").astype(f32)
        bits = bl[:, :, 4:8].copy().view("<u4").astype(np.int64)
        q = np.concatenate((bl[:, :, 8:] & 15, bl[:, :, 8:] >> 4), axis=2)
        q = q | (((bits >> np.arange(32)) & 1) << 4)
        return "Q5_1", q.astype(np.int8).reshape(N, K), dm[:, :, 0], -dm[:, :, 1]
    KS = K // 256
    if t == 23:
        bl = np.asarray(raw).reshape(N, KS, 136)
        d = np.ascontiguousarray(bl[:, :, 0:2]).view(np.float16).astype(f32)[..., 0]
        sh = np.ascontiguousarray(bl[:, :, 2:4]).view(np.uint16)[..., 0].astype(np.int64)
        sl = bl[:, :, 4:8].astype(np.int64)
        j = np.arange(8)
        ls = ((sl[:, :, j // 2] >> (4 * (j % 2))) & 15) | (((sh[:, :, None] >> (2 * j)) & 3) << 4)
        a = (d[..., None] * (ls - 32).astype(f32)).astype(f32).reshape(N, K // 32)
        qs = bl[:, :, 8:136].reshape(N, KS, 8, 16)
        번호 = np.concatenate([qs & 15, qs >> 4], 3)                               # 아래블록마다 칸 0 … 15 (아래 니블) · 16 … 31 (위 니블)
        return "IQ4_XS", IQ4코드북[번호].reshape(N, K), a, None
    if t in (12, 13):
        bl = np.asarray(raw).reshape(N, KS, 144 if t == 12 else 176)
        d = np.ascontiguousarray(bl[:, :, 0:2]).view(np.float16).astype(f32)[..., 0]
        m = np.ascontiguousarray(bl[:, :, 2:4]).view(np.float16).astype(f32)[..., 0]
        s, tt = _척최소K(bl[:, :, 4:16])
        a = (d[..., None] * s.astype(f32)).astype(f32).reshape(N, K // 32)
        b = (m[..., None] * tt.astype(f32)).astype(f32).reshape(N, K // 32)
        if t == 12:
            qs = bl[:, :, 16:144].reshape(N, KS, 4, 32)                       # 덩이 c (값 64 개)마다 바이트 32 개
            q = np.stack([qs & 15, qs >> 4], 3)                               # 아래블록 2c (아래 니블) · 2c + 1 (위 니블)
        else:
            qh = bl[:, :, 16:48][:, :, None, :]                               # 높은 비트: 덩이 c 의 아래블록 2c 는 비트 2c, 2c + 1 은 비트 2c + 1
            qs = bl[:, :, 48:176].reshape(N, KS, 4, 32)
            c = np.arange(4)[None, None, :, None]
            q = np.stack([(qs & 15) + (((qh >> (2 * c)) & 1) << 4), (qs >> 4) + (((qh >> (2 * c + 1)) & 1) << 4)], 3)
        return ("Q4_K" if t == 12 else "Q5_K"), q.reshape(N, K).astype(np.int8), a, b
    assert t == 14, t
    bl = np.asarray(raw).reshape(N, KS, 210)
    ql = bl[:, :, 0:128].reshape(N, KS, 2, 64)                                # 반쪽 n (값 128 개)마다 낮은 4비트 64 바이트
    qh = bl[:, :, 128:192].reshape(N, KS, 2, 32)                              # 높은 2비트 32 바이트
    sc = np.ascontiguousarray(bl[:, :, 192:208]).view(np.int8)
    d = np.ascontiguousarray(bl[:, :, 208:210]).view(np.float16).astype(f32)[..., 0]
    lo, hi = ql[..., :32], ql[..., 32:]
    q = np.stack([(lo & 15) | (((qh >> 0) & 3) << 4), (hi & 15) | (((qh >> 2) & 3) << 4),
                  (lo >> 4) | (((qh >> 4) & 3) << 4), (hi >> 4) | (((qh >> 6) & 3) << 4)], 3).astype(np.int16) - 32
    a = (d[..., None] * sc.astype(f32)).astype(f32).reshape(N, K // 16)      # 아래블록 k (값 16k … 16k + 15) 의 척도 sc[k]
    return "Q6_K", q.reshape(N, K).astype(np.int8), a, None


def 행렬곱K(x, w, 치우침, 자리수=2):
    """정수 블록 계약의 k-양자화 출력 [행][열] — 문서/계약.md 1절 그대로 칸마다(느린 참조 — 행렬곱K블라스 의 자체 시험용).
    Q4_K · Q5_K: 아래블록 j(= 활성값 블록 j)마다 S_j = Σ n · q, T_j = Σ n (정확), u_j = S_j · 2^(E − 13), w_j = T_j · 2^(E − 13) (정확),
    y ← 곱해더하기(u_j, a_j, y), y ← 곱해더하기(−w_j, b_j, y) (j 차례, 0 에서 — 사슬 하나), 출력 = y + 치우침.
    Q6_K: 아래블록 k(16 칸)마다 S_k = Σ n · q, u_k = S_k · 2^(E_⌊k/2⌋ − 13), y ← 곱해더하기(u_k, a_k, y), 출력 = y + 치우침.
    GeulPUv2 빠른 계약 F1(자리수 1): n 은 한 자리(|n| ≤ 127), 2^(E − 13) 대신 2^(E − 5) — 나머지 식 · 차례는 같다.
    GeulPUv2 1.0.0 1-6c — IQ4_XS: 코드북 값이 |q| ≤ 127 이라 S = Σ n · q 가 2²⁴ 를 넘을 수 있어 Q8_0 과 같은 정수 블록 계약(1 절 3 · 4 —
    자리마다 S_j, u = v₁ + v₀ 의 반올림 하나)에 q = 코드북 값, d = a_j 로 — 행렬곱 그대로."""
    형식, q, a, b = w
    if 형식 == "IQ4_XS":
        return 행렬곱(x, np.asarray(q, np.int64).T, np.ascontiguousarray(np.asarray(a, f32).T), 치우침, 자리수)
    D, E = 자리로(np.asarray(x, f32), 자리수)
    n = (D[0] if 자리수 == 1 else D[1] * 256 + D[0]).astype(np.int64)     # |n| ≤ 2¹⁴ (자리 하나 127)
    P = 8 * 자리수 - 3
    M, K = n.shape
    N = q.shape[0]
    L = 16 if 형식 == "Q6_K" else 32
    qi = np.asarray(q, np.int64)
    y = np.zeros((M, N), f32)
    for j in range(K // L):
        S = n[:, L * j:L * j + L] @ qi[:, L * j:L * j + L].T                  # 정확한 정수 [M][N]
        e = E[:, (L * j) // 32][:, None] - P
        u = np.ldexp(S.astype(np.float64), e).astype(f32)                    # 정확(|S| < 2²⁴)
        y = fma32(u, np.broadcast_to(np.asarray(a, f32)[:, j][None, :], u.shape), y)
        if b is not None:
            T = n[:, 32 * j:32 * j + 32].sum(1)[:, None]
            w_ = np.broadcast_to(np.ldexp(T.astype(np.float64), e).astype(f32), u.shape)
            y = fma32(-w_, np.broadcast_to(np.asarray(b, f32)[:, j][None, :], u.shape), y)
    return 더(y, np.asarray(치우침, f32)[None, :])


def 행렬곱K블라스(x, w, 치우침, 일꾼=8, 칸한도=1 << 25, 자리수=2):
    """행렬곱K 와 같은 값(큰 모양의 CPU 참조). 블록 합 S 를 자리마다 짧은실수 행렬곱(BLAS)으로 — 자리 하나의 부분합이 정수로 2²⁴ 아래
    (Q5_K: 128 · 31 · 32)라 어느 순서로 더해도 정확하다 — S = 256 · S₁ + S₀ 는 fp64 로(정확). 열을 덩이로 나눠 일꾼에게.
    GeulPUv2 빠른 계약 F1(자리수 1): S = S₀, 척 2^(E − 5). 1-6c — IQ4_XS 는 Q8_0 의 계약(행렬곱블라스 — q = 코드북 값, d = a_j)."""
    from concurrent.futures import ThreadPoolExecutor
    형식, q, a, b = w
    if 형식 == "IQ4_XS":
        return 행렬곱블라스(x, q, a, 치우침, 일꾼=일꾼, 칸한도=칸한도, 자리수=자리수)
    D, E = 자리로(np.asarray(x, f32), 자리수)
    P = 8 * 자리수 - 3
    M, K = D.shape[1:]
    N = q.shape[0]
    L = 16 if 형식 == "Q6_K" else 32
    KL = K // L
    Df = D.astype(f32).reshape(자리수, M, KL, L).transpose(0, 2, 1, 3).copy()        # [자리수][KL][M][L]
    배 = np.ldexp(np.float64(1), (E - P)).T[:, :, None]                               # [KB][M][1]
    if L == 16:
        배 = np.repeat(배, 2, axis=0)                                                  # 아래블록 k 는 활성값 블록 ⌊k/2⌋
    wT = None
    if b is not None:
        n = (D[0] if 자리수 == 1 else D[1] * 256 + D[0]).astype(np.int64)
        wT = (n.reshape(M, KL, L).sum(2).T[:, :, None].astype(np.float64) * 배).astype(f32)     # [KL][M][1] (정확)
    덩이 = max(32, min(4096, 칸한도 // max(1, KL * M)) // 32 * 32)
    y = np.zeros((M, N), f32)

    def 열(n0):
        n1 = min(N, n0 + 덩이)
        qb = np.ascontiguousarray(np.asarray(q[n0:n1], f32).reshape(n1 - n0, KL, L).transpose(1, 2, 0))   # [KL][L][n]
        if 자리수 == 1:
            S = np.matmul(Df[0], qb).astype(np.float64)
        else:
            S = np.matmul(Df[1], qb).astype(np.float64) * 256 + np.matmul(Df[0], qb).astype(np.float64)
        u = (S * 배).astype(f32)                                                                           # [KL][M][n]
        ab = np.asarray(a[n0:n1], f32).T
        bb = None if b is None else np.asarray(b[n0:n1], f32).T
        yy = np.zeros((M, n1 - n0), f32)
        for j in range(KL):
            yy = fma32(u[j], np.broadcast_to(ab[j][None, :], yy.shape), yy)
            if bb is not None:
                yy = fma32(np.broadcast_to(-wT[j], yy.shape), np.broadcast_to(bb[j][None, :], yy.shape), yy)
        y[:, n0:n1] = yy
    with ThreadPoolExecutor(일꾼) as ex:
        list(ex.map(열, range(0, N, 덩이)))
    return 더(y, np.asarray(치우침, f32)[None, :])


def 임베딩K(w, ids):
    """낱말표가 k-양자화일 때의 임베딩 [토큰][D] — Q4_K · Q5_K: a_j · q − b_j (곱은 정확, 뺄셈에서 반올림 하나), Q6_K: a_k · q (정확).
    1-6c — IQ4_XS: a_j · q (a_j 는 가수 17 비트 안, |q| ≤ 127 — 곱이 정확)."""
    형식, q, a, b = w
    ids = np.asarray(ids)
    qq = q[ids].astype(f32)
    if 형식 == "Q6_K":
        return 곱(qq, np.repeat(a[ids], 16, axis=1))
    if 형식 == "IQ4_XS":
        return 곱(qq, np.repeat(a[ids], 32, axis=1))
    return 빼기(곱(qq, np.repeat(a[ids], 32, axis=1)), np.repeat(b[ids], 32, axis=1))


# ── 0.12.0 12-3e — Qwen3.5(구조 qwen35)의 새 연산: 출력 게이트(계약 4.9) · 선형 어텐션 GDN(계약 4.10 — 문서/블록조합.md) ─────────────
로그상수 = {"ln2_hi": "0.69313812255859375", "ln2_lo": "0.0000090580006144591607153415679931640625",
          "Lp1": "0.666666686534881591796875", "Lp2": "0.4000000059604644775390625", "Lp3": "0.2857142984867095947265625",
          "Lp4": "0.22222198545932769775390625", "Lp5": "0.18183572590351104736328125", "Lp6": "0.15313838422298431396484375",
          "Lp7": "0.14798198640346527099609375", "루트2": "1.41421353816986083984375"}
_L = {n: f32(float(v)) for n, v in 로그상수.items()}
눈금128 = f32(0.088388346135616302490234375)                  # fp32(1/√128) — 0x3DB504F3


def 시그모이드(x):
    """계약 4.9 — σ(x): e = 적힌지수(0 − |x|), x ≥ 0 이면 1 / (1 + e), 아니면 e / (1 + e)(연산마다 IEEE 반올림 — 규칙 R)."""
    x = np.asarray(x, f32)
    e = 적힌지수(빼기(f32(0), np.abs(x)))
    d = 더(f32(1), e)
    return np.where(버림(x) >= 0, 나눔(f32(1), d), 나눔(e, d)).astype(f32)


겔루a = f32(1.5957691669464111328125)                    # fp32(2 · √(2/π)) — 0x3FCC422A
겔루b = f32(0.071354813873767852783203125)               # fp32(2 · √(2/π) · 0.044715) — 0x3D922279


def 겔루(g, u):
    """계약 4.12 — Gemma 4 의 GeGLU h = GELU(g) · u. GELU 는 tanh 근사(½ g (1 + tanh(√(2/π) (g + 0.044715 g³))) = g · σ(2 √(2/π) (g + 0.044715 g³)))
    를 4.9 의 σ 로: s = g · g, t = s · g, y = 곱해더하기(겔루b, t, 겔루a · g), h = (g · σ(y)) · u(연산마다 IEEE 반올림)."""
    g, u = np.asarray(g, f32), np.asarray(u, f32)
    with np.errstate(over="ignore"):                               # 넘치면 IEEE 대로 무한(σ(±∞) 는 1 · 0)
        t = 곱(곱(g, g), g)
        y = fma32(np.broadcast_to(겔루b, t.shape), t, 곱(겔루a, g))
    return 곱(곱(g, 시그모이드(y)), u)


층입력c_h = f32(0.707106769084930419921875)               # fp32(√½) — 0x3F3504F3


def 층입력스케일(n):
    """계약 4.12 의 9 — c_p = 제곱근(짧은실수(n / 2))(IEEE 바른 반올림 — n 256 이면 0x413504F3)."""
    assert n % 2 == 0, n
    return 제곱근(f32(n // 2))


def 층입력(e, u, w, n, eps=1e-6):
    """계약 4.12 의 9 — Gemma 4 E2B · E4B 의 층마다의 입력(PLE) p [토큰][층 수 · n]: e 는 per_layer_token_embd 의 행(파일의 값 그대로),
    u = per_layer_model_proj · e₀(1 절의 행렬곱 — e₀ 는 √너비를 곱하기 전의 임베딩), w 는 per_layer_proj_norm(n 칸).
    y = u 를 n 칸씩 머리정규화(D = n)로 — 가중치 w′ = w · c_h(곱 하나), p = y + e · c_p(곱 하나 · 더하기 하나)."""
    e, u = np.asarray(e, f32), np.asarray(u, f32)
    assert e.shape == u.shape and e.shape[1] % n == 0, (e.shape, u.shape, n)
    y = 머리정규화(u, 곱(np.asarray(w, f32), 층입력c_h), eps, n)
    return 더(y, 곱(e, 층입력스케일(n)))


def 소프트캡(z, c):
    """계약 4.12 — 로짓의 소프트캡 c · tanh(z / c) = 2c · σ(2z / c) − c 를 4.9 의 σ 로: y = z · fp32(2 / c), 결과 = 곱해더하기(2c, σ(y), −c)
    (2c · −c 는 짧은실수로 정확해야 한다 — Gemma 4 는 c = 30)."""
    c = float(c)
    assert float(f32(2 * c)) == 2 * c and float(f32(c)) == c, "소프트캡 c 는 짧은실수로 정확해야 한다"
    z = np.asarray(z, f32)
    y = 곱(z, f32(2.0 / c))
    s = 시그모이드(y)
    return fma32(np.broadcast_to(f32(2 * c), s.shape), s, np.broadcast_to(f32(-c), s.shape))


def 실루(x):
    """SiLU(x) — swiglu 의 s 와 같은 식(계약 4.3): e = 적힌지수(0 − |x|), x ≥ 0 이면 x / (1 + e), 아니면 (x · e) / (1 + e)."""
    x = np.asarray(x, f32)
    e = 적힌지수(빼기(f32(0), np.abs(x)))
    d = 더(f32(1), e)
    return np.where(버림(x) >= 0, 나눔(x, d), 나눔(곱(x, e), d)).astype(f32)


def 로그1p(x):
    """계약 4.10 — log(1 + x), 0 ≤ x ≤ 1(fdlibm s_log1pf.c 의 식을 이 구간으로 줄인 것): u = 1 + x, c = x − (u − 1)(u 의 반올림 오차 — 정확),
    u ≥ fp32(√2) 이면 k = 1 · m = u · 0.5, 아니면 k = 0 · m = u(정확), f = m − 1(정확), s = f / (2 + f), z = s · s, hfsq = (0.5 · f) · f,
    t = 곱해더하기(Lp7, z, Lp6) → … → 곱해더하기(t, z, Lp1), R = z · t, 보정 = (k ? ln2_lo : 0) + c / u,
    결과 = (k ? ln2_hi : 0) − ((hfsq − (s · (hfsq + R) + 보정)) − f) — 연산마다 IEEE 반올림(규칙 R)."""
    x = np.asarray(x, f32)
    u = 더(f32(1), x)
    c = 빼기(x, 빼기(u, f32(1)))
    k1 = 버림(u) >= _L["루트2"]
    m = np.where(k1, 곱(u, f32(0.5)), u).astype(f32)
    f = 빼기(m, f32(1))
    s = 나눔(f, 더(f32(2), f))
    z = 곱(s, s)
    hfsq = 곱(곱(f32(0.5), f), f)
    t = fma32(_L["Lp7"], z, _L["Lp6"])
    for n in ("Lp5", "Lp4", "Lp3", "Lp2", "Lp1"):
        t = fma32(t, z, _L[n])
    R = 곱(z, t)
    보정 = 더(np.where(k1, _L["ln2_lo"], f32(0)).astype(f32), 나눔(c, u))
    안 = 빼기(hfsq, 더(곱(s, 더(hfsq, R)), 보정))
    return 빼기(np.where(k1, _L["ln2_hi"], f32(0)).astype(f32), 빼기(안, f))


def 소프트플러스(u):
    """계약 4.10 — softplus(u) = max(u, 0) + log1p(e^(−|u|)): e = 적힌지수(0 − |u|), L = 로그1p(e), u > 0 이면 u + L, 아니면 L."""
    u = np.asarray(u, f32)
    L = 로그1p(적힌지수(빼기(f32(0), np.abs(u))))
    return np.where(버림(u) > 0, 더(u, L), L).astype(f32)


def _가닥합(x):
    """rms정규화 의 합 S — 가닥 t(0 … 255)의 부분합 p_t = Σ_{c ≡ t (mod 256), c 오름차순} x_c · x_c, 128 부터 반씩 접기. x [행][D] → [행]."""
    R, D = x.shape
    p = np.zeros((R, 256), f32)
    with np.errstate(over="ignore"):
        for c0 in range(0, D, 256):
            b = x[:, c0:c0 + 256]
            n = b.shape[1]
            p[:, :n] = 더(p[:, :n], 곱(b, b))
    접기 = 128
    while 접기 > 0:
        p[:, :접기] = 더(p[:, :접기], p[:, 접기:2 * 접기])
        접기 //= 2
    return p[:, 0]


def L2정규화(x, eps, hd=128):
    """계약 4.10 3 — 헤드(hd 칸)마다 x / max(‖x‖, eps): S = 가닥합(rms정규화 와 같은 가닥 · 접기 — 간격 hd/2 부터), n = 제곱근(S),
    r = 1 / max(n, eps), y = x · r(반올림 하나씩). x [n][헤드 · hd]."""
    x = np.asarray(x, f32)
    n_, A = x.shape
    y = x.reshape(n_ * (A // hd), hd)
    r = 나눔(f32(1), np.maximum(제곱근(_가닥합(y)), f32(eps)))
    return 곱(y, r[:, None]).reshape(n_, A)


def 합성곱4(x, w, 상태=None):
    """계약 4.10 2 — 채널마다 커널 4 의 인과 합성곱: y_t = w₀ · x_(t−3)(곱), y ← 곱해더하기(w₁, x_(t−2), y), y ← 곱해더하기(w₂, x_(t−1), y),
    y ← 곱해더하기(w₃, x_t, y) — t 앞의 행은 상태(그 시퀀스의 앞 세 행 — 없으면 0). x [T][채널], w [채널][4](칸 0 이 가장 오래된 토큰)
    → (y [T][채널], 새 상태 [3][채널] — 끝의 세 행)."""
    x = np.asarray(x, f32)
    T, Cn = x.shape
    xp = np.concatenate([np.zeros((3, Cn), f32) if 상태 is None else np.asarray(상태, f32), x], 0)
    w = np.asarray(w, f32)
    y = 곱(w[None, :, 0], xp[0:T])
    for j in (1, 2, 3):
        y = fma32(np.broadcast_to(w[None, :, j], (T, Cn)), xp[j:j + T], y)
    return y, xp[T:T + 3].copy()


def _열합(S, x):
    """Σ_i S[h][i][j] · x[h][i] — 행 블록 넷(i ∈ [32b, 32b + 32))마다 P_b = S_(32b)j · x_(32b), i 오름차순으로 P_b ← 곱해더하기(S_ij, x_i, P_b),
    합 = (P₀ + P₁) + (P₂ + P₃). S [H][128][128], x [H][128] → [H][128]. 블록 넷의 사슬은 서로 따로라 함께 한 걸음씩 민다(차례는 블록마다 그대로)."""
    H, d, _ = S.shape
    Sb = S.reshape(H, 4, 32, d)
    xb = np.asarray(x, f32).reshape(H, 4, 32)
    P = 곱(Sb[:, :, 0, :], xb[:, :, 0][:, :, None])                # [H][블록][j]
    for i in range(1, 32):
        P = fma32(Sb[:, :, i, :], np.broadcast_to(xb[:, :, i][:, :, None], P.shape), P)
    return 더(더(P[:, 0], P[:, 1]), 더(P[:, 2], P[:, 3]))


def GDN(q, k, v, 베타, 감마, S=None):
    """계약 4.10 5 — 선형 어텐션(gated delta net)의 순환 계산, 토큰 차례로. q · k · v [T][H][128](v 헤드 h 에 k 헤드 h mod H_k 를 짝지은 차례),
    베타 · 감마 [T][H], S [H][128(i — k 칸)][128(j — v 칸)] fp32(없으면 0). 토큰마다: S ← 감마 · S(곱), kv = _열합(S, k),
    δ_j = (v_j − kv_j) · 베타(빼기 · 곱), S_ij ← 곱해더하기(k_i, δ_j, S_ij), o = _열합(S, q). 돌려줌: (o [T][H][128], 끝의 S)."""
    q, k, v = (np.asarray(a, f32) for a in (q, k, v))
    T, H, d = q.shape
    assert d == 128, d
    S = np.zeros((H, d, d), f32) if S is None else np.asarray(S, f32).copy()
    o = np.empty((T, H, d), f32)
    for t in range(T):
        S = 곱(S, np.asarray(감마[t], f32)[:, None, None])
        kv = _열합(S, k[t])
        δ = 곱(빼기(v[t], kv), np.asarray(베타[t], f32)[:, None])
        S = fma32(np.broadcast_to(k[t][:, :, None], S.shape), np.broadcast_to(δ[:, None, :], S.shape), S)
        o[t] = _열합(S, q[t])
    return o, S


def 게이트(o, g):
    """계약 4.9 2 — 어텐션 출력 o(= O / L)에 σ(게이트) 를 원소마다 곱한다(곱 하나)."""
    return 곱(o, 시그모이드(g))


# ── 0.12.0 12-3g — 계약 4.11: MoE FFN(라우터 · softmax · 상위 k · 무게 · 합) ─────────────────────────────────────────────────
무게하한 = f32(2.0 ** -14)                      # 4.11 4 — llama.cpp 의 하한 6.103515625e-5 와 같은 값


def 활성값16(x, 자리수=2):
    """활성값을 행렬곱의 입력 형식(블록 32 칸 · 자리 둘 — 빠른 모드는 하나)으로 바꾼 값을 fp32 로: x_q = n · 2^(E − P)(n 은 자리로 의 정수,
    P = 8 · 자리수 − 3). |n| ≤ 2¹⁴ 라 fp32 에 정확하고, 2 의 거듭제곱 곱은 규칙 R 밖에서 정확하다(곱 으로 — 비정규수는 0)."""
    x = np.asarray(x, f32)
    M, K = x.shape
    D, E = 자리로(x, 자리수)
    P = 8 * 자리수 - 3
    n = (D[1] * 256 + D[0]) if 자리수 == 2 else D[0]
    배 = np.repeat(np.ldexp(f32(1), E - P).astype(f32), 32, axis=1)
    return 곱(n.astype(f32), 배)


def 라우터FMA(h, W, 자리수=2):
    """계약 4.11 1 과 비교한 다른 길(12-3g-1 — 계약은 블록 계약을 골랐다: 수학 참조에 더 가깝다) — 라우터 로짓 l_e 를 fp32 FMA 체인으로:
    x = 활성값16(h), l_e = x_0 · W_e,0(곱 하나), 그다음 k 오름차순으로 l_e ← FMA(x_k, W_e,k, l_e). W [전문가][K] 는 파일의 F32 값 그대로(16비트
    블록으로 바꾸지 않는다). 시험/참조35.py --라우터fma 가 쓴다."""
    x = 활성값16(h, 자리수)
    W = np.asarray(W, f32)
    l = 곱(x[:, 0:1], W[None, :, 0])
    for k in range(1, x.shape[1]):
        l = fma32(x[:, k:k + 1], W[None, :, k], l)
    return l


def 소프트맥스전문가(l):
    """계약 4.11 2 — m = max l, e_i = 적힌지수(l_i − m), 가닥 t (0 … 31)의 부분합 p_t = Σ_{i ≡ t (mod 32), i 오름차순} e_i 를 16 부터 반씩
    접은(p_t ← p_t + p_{t+접기}) 합 S, p_i = e_i / S. rms정규화 의 접기와 같은 꼴(가닥 32 — 커널은 워프 하나의 나비)."""
    l = np.asarray(l, f32)
    R, E = l.shape
    m = l.max(-1, keepdims=True)
    e = 적힌지수(빼기(l, m))
    p = np.zeros((R, 32), f32)
    for c0 in range(0, E, 32):
        b = e[:, c0:c0 + 32]
        p[:, :b.shape[1]] = 더(p[:, :b.shape[1]], b)
    접기 = 16
    while 접기 > 0:
        p[:, :접기] = 더(p[:, :접기], p[:, 접기:2 * 접기])
        접기 //= 2
    return 나눔(e, p[:, 0:1])


def 상위k(l, k):
    """계약 4.11 3 — l 의 내림차순(같으면 작은 번호 먼저) 앞 k 개의 전문가 번호 [행][k](순위 차례)."""
    return np.argsort(-np.asarray(l, f32), axis=-1, kind="stable")[:, :k]


def 전문가무게(p, 고른):
    """계약 4.11 4 — s = Σ_r p_(e_r)(순위 차례의 더하기), w_r = p_(e_r) / max(s, 2⁻¹⁴)."""
    pr = np.take_along_axis(np.asarray(p, f32), 고른, -1)
    s = pr[:, 0]
    for r in range(1, pr.shape[1]):
        s = 더(s, pr[:, r])
    return 나눔(pr, np.maximum(s, 무게하한)[:, None])


def 시그모이드전문가(l, b, k, 정규화=True, 배율=1.0):
    """0.24.0 24-2 — 계약 4.13 8(deepseek2 의 라우팅): p = σ(l)(4.9), 고르는 점수 s = p + b(덧셈 하나 — b 는 exp_probs_b, 없으면 0),
    상위 k 는 s 로(4.11 3), 가중치는 고른 전문가의 p — 정규화가 참이면 4.11 4(순위 차례의 합 · max(합, 2⁻¹⁴) · 나눗셈 하나), 배율이 1 이
    아니면 그다음 곱 하나(fp32(배율)). → (고른 [행][k], 가중치 [행][k])."""
    p = 시그모이드(l)
    s = 더(p, np.asarray(b, f32)[None, :]) if b is not None else p
    고른 = 상위k(s, k)
    w = 전문가무게(p, 고른) if 정규화 else np.take_along_axis(p, 고른, -1).astype(f32)
    if f32(배율) != f32(1):
        w = 곱(w, f32(배율))
    return 고른, w


def 전문가합(w, ys):
    """계약 4.11 6 — o = w_0 · y_0(곱 하나), 그다음 r = 1 … k − 1 차례로 o ← FMA(w_r, y_r, o). w [행][k], ys [k][행][D]."""
    w = np.asarray(w, f32)
    o = 곱(w[:, 0:1], ys[0])
    for r in range(1, w.shape[1]):
        o = fma32(np.broadcast_to(w[:, r:r + 1], o.shape), ys[r], o)
    return o


def 라우터배율(D):
    """0.24.0 24-5 — 계약 4.12 의 10(Gemma 4 26B-A4B): c_r = 1 ÷ 제곱근(짧은실수(너비))(연산마다 IEEE 바른 반올림 — llama.cpp 의
    1.0f / sqrtf(너비) 와 같은 식. 너비 2,816 이면 0x3C9A5FB2 — 1/√너비 의 바른 반올림과도 같다)."""
    return 나눔(f32(1), 제곱근(f32(D)))


def 라우터가중(s, D):
    """계약 4.12 의 10 — 라우터 입력 h_r = RMSNorm(x; w′) 의 가중치 w′_c = s_c · c_r(곱 하나 — s 는 ffn_gate_inp.scale)."""
    return 곱(np.asarray(s, f32), 라우터배율(D))


def 전문가배율(w, s, 고른):
    """계약 4.12 의 10 — 무게 w_r ← w_r · s_(e_r)(곱 하나 — s 는 ffn_down_exps.scale, 전문가마다 짧은실수 하나). w · 고른 [행][k]."""
    return 곱(np.asarray(w, f32), np.asarray(s, f32)[np.asarray(고른)])


# ── #96 2단계 — Jacobian lens(계약 5.4): u = J x 를 배정밀도의 차례 합으로 ───────────────────────────────────────────────────────

def J곱(J, x):
    """계약 5.4 의 2 — u = J x. J [D′][D] 반실수(값 그대로 — 비정규수도), x [행][D] 짧은실수(규칙 R 의 입력 읽기) → u [행][D′] 짧은실수.
    칸 i 마다 배정밀도 s ← +0 에서 j = 0 … D − 1 차례로 s ← s + J[i][j] · x_j — 곱은 정확(반실수 11 + 짧은실수 24 비트), 더하기마다
    가까운 반올림, 곱해더하기 없음(numpy 는 곱을 따로 낸 뒤 더한다). 끝에 규칙 R 의 반올림 한 번(곱 과 같은 문턱 — 정확한 값 대신 s)."""
    Jt = np.ascontiguousarray(np.asarray(J, np.float16).astype(np.float64).T)      # [D][D′] — 줄 j 가 열 j
    xd = 버림(x).astype(np.float64)
    if xd.ndim == 1:
        xd = xd[None, :]
    s = np.zeros((xd.shape[0], Jt.shape[1]), np.float64)
    for j in range(Jt.shape[0]):
        s += xd[:, j:j + 1] * Jt[j][None, :]
    if not 비정규수버림:
        return s.astype(f32)
    return np.where(np.abs(s) < _문턱, np.copysign(0.0, s), s).astype(f32)


# ── 0.25.0 25-1 — 계약 4.15: Inkling 2(구조 inkling2_loop · inkling2 — 문서/0.25.0.md) ───────────────────────────────────────────────
# 블록 어텐션 잔차 · 층 반복의 제어 · 짧은 합성곱(정적 · 동적 탭) · L2 노름 클리핑 · 로그 스케일 τ · 상대 위치 편향 · 어텐션 싱크(어텐션 의
# 편향 · 싱크) · SITU. 행렬곱은 1 절(F32 행렬 — 블록 어텐션 잔차의 질의 · 반복 제어 · 라우터는 1.3 의 16비트 블록), 그 밖은 짧은실수 연산
# (규칙 R)의 차례를 정한다.

def 역제곱근상수(n):
    """계약 4.15 — fp32(1 / √n) 을 1 ÷ 제곱근(짧은실수(n)) 으로(연산마다 IEEE 바른 반올림 — 라우터배율 과 같은 식): 짧은 합성곱의 √5 · √9,
    블록 어텐션 잔차의 √너비."""
    return 나눔(f32(1), 제곱근(f32(n)))


def L2클립(x, c, hd):
    """계약 4.15 — 헤드(hd 칸)마다 L2 노름 클리핑 x · min(1, c / (‖x‖ + 10⁻⁶)): S = 가닥합(rms정규화 와 같은 가닥 · 접기), 노름 = 제곱근(S),
    d = 노름 + fp32(10⁻⁶), f = fp32(c) / d, f ← min(f, 1)(정확), y = x · f(곱 하나 — f = 1 이면 그대로). x [행][헤드 · hd]."""
    x = np.asarray(x, f32)
    n_, A = x.shape
    y = x.reshape(n_ * (A // hd), hd)
    d = 더(제곱근(_가닥합(y)), f32(1e-6))
    f = np.minimum(나눔(f32(c), d), f32(1)).astype(f32)
    return 곱(y, f[:, None]).reshape(n_, A)


def 로그(x):
    """계약 4.15 — ln x(x ≥ 1, 짧은실수): x = m · 2^k(m ∈ [1, 2) — 정확), L = 로그1p(m − 1)(4.10 의 식 — m − 1 은 정확),
    결과 = 곱해더하기(k, ln2_hi, 곱해더하기(k, ln2_lo, L))(ln2_hi 의 가수는 16 비트라 k · ln2_hi 는 정확)."""
    x = np.asarray(x, f32)
    assert (x >= 1).all(), "로그 는 x ≥ 1"
    m, e = np.frexp(x.astype(np.float64))                         # x = m · 2^e, m ∈ [0.5, 1)
    k = (e - 1).astype(f32)
    L = 로그1p(빼기((m * 2).astype(f32), f32(1)))
    return fma32(k, np.broadcast_to(_L["ln2_hi"], k.shape), fma32(k, np.broadcast_to(_L["ln2_lo"], k.shape), L))


def 로그스케일(위치, 바닥, 알파):
    """계약 4.15 — 전체 어텐션 층의 τ(위치) = 1 + α · ln(max(1, (위치 + 1) / 바닥)): u = fp32(위치 + 1) / fp32(바닥)(나눗셈 하나 — 바닥이 2 의
    거듭제곱이면 정확), u ≤ 1 이면 τ = 1, 아니면 τ = 곱해더하기(fp32(α), 로그(u), 1). 위치 [n](정수, 2²⁴ 미만) → τ [n]. 위치만의 함수라
    엔진은 RoPE 표처럼 호스트에서 짓는다."""
    위 = np.asarray(위치, np.int64)
    assert 위.size == 0 or 위.max() < 2 ** 24
    u = 나눔((위 + 1).astype(f32), f32(바닥))
    τ = np.ones(u.shape, f32)
    큼 = u > 1
    if 큼.any():
        τ[큼] = fma32(np.broadcast_to(f32(알파), int(큼.sum())), 로그(u[큼]), np.ones(int(큼.sum()), f32))
    return τ


def 상대편향표(r, W):
    """계약 4.15 — 상대 위치 편향의 표: 행 · 헤드마다 거리 d(0 … 범위 − 1)의 β_d = Σ_k r_k · W[d][k] 를 k 오름차순의 곱해더하기 체인으로
    (β = r₀ · W[d][0](곱), β ← 곱해더하기(r_k, W[d][k], β)). r [행][헤드][R](클리핑 · τ 뒤), W [범위][R](파일의 F32 값 그대로) → [행][헤드][범위]."""
    r, W = np.asarray(r, f32), np.asarray(W, f32)
    b = 곱(r[:, :, 0:1], W[None, None, :, 0])
    for k in range(1, r.shape[2]):
        b = fma32(np.broadcast_to(r[:, :, k:k + 1], b.shape), np.broadcast_to(W[None, None, :, k], b.shape), b)
    return b


def 블록섞기(상태들, x, Qn, QE, eps=1e-6):
    """계약 4.15 — 블록 어텐션 잔차: S = [상태들 …, x](만든 차례, x 가 끝)마다 Ŝ_s = RMSNorm0(S_s)(4.1 — 무게 1), 점수 z_(s,j) = Ŝ_s · Q_j(1 절 —
    질의 Q [nq][D] 는 1.3 의 16비트 블록 (Qn, QE)), z ← z · c_D(c_D = 역제곱근상수(D) — 곱 하나), 상태끼리 softmax: m = max_s z, e_s = 적힌지수(z_s − m),
    합 = e₀ + e₁ + …(상태 차례), p_s = e_s / 합. 출력 o_j = p₀ · Ŝ₀(곱) 그다음 상태 차례로 o_j ← 곱해더하기(p_s, Ŝ_s, o_j).
    상태 [행][D] 의 목록 · x [행][D] → [행][nq][D]."""
    S = [np.asarray(s, f32) for s in list(상태들) + [x]]
    T, D = S[0].shape
    one = np.ones(D, f32)
    Sh = [rms정규화(s, one, eps) for s in S]
    nq = Qn.shape[0]
    c = 역제곱근상수(D)
    z = np.stack([곱(행렬곱16(s, Qn, QE, np.zeros(nq, f32)), c) for s in Sh])     # [상태][행][nq]
    e = 적힌지수(빼기(z, z.max(0)[None]))
    합 = e[0]
    for s in range(1, len(S)):
        합 = 더(합, e[s])
    p = 나눔(e, 합[None])
    o = 곱(p[0][:, :, None], Sh[0][:, None, :])
    for s in range(1, len(S)):
        o = fma32(np.broadcast_to(p[s][:, :, None], o.shape), np.broadcast_to(Sh[s][:, None, :], o.shape), o)
    return o


def 탄(x):
    """계약 4.15 — tanh(x) = 2σ(2x) − 1 을 4.12 의 소프트캡(c = 1)으로: y = x · 2(정확), 결과 = 곱해더하기(2, σ(y), −1)."""
    return 소프트캡(x, 1.0)


def 반복제어(c, m, 아래, 이득, 잊기, eps=1e-6):
    """계약 4.15 — 층 반복의 두 번째 패스부터 입력 c 와 메시지 m 을 섞는다: a = 아래 · [RMSNorm0(c) | RMSNorm0(m)](1 절), g = 탄(이득 · a),
    f = 탄(잊기 · a), t = 곱해더하기(−f, c, c), 결과 = 곱해더하기(g, m, t). 아래 · 이득 · 잊기 는 1.3 의 16비트 블록 (n, E)."""
    c, m = np.asarray(c, f32), np.asarray(m, f32)
    one = np.ones(c.shape[1], f32)
    a = 행렬곱16(np.concatenate([rms정규화(c, one, eps), rms정규화(m, one, eps)], 1), 아래[0], 아래[1], np.zeros(아래[0].shape[0], f32))
    g = 탄(행렬곱16(a, 이득[0], 이득[1], np.zeros(이득[0].shape[0], f32)))
    f = 탄(행렬곱16(a, 잊기[0], 잊기[1], np.zeros(잊기[0].shape[0], f32)))
    return fma32(g, m, fma32(-f, c, c))


def 짧은합성곱(y, w, 상태=None, 동적=None, 헤드=1):
    """계약 4.15 — 짧은 인과 합성곱(탭 n)과 잔차: 정적 탭 w [채널][n](칸 0 이 가장 오래된 토큰 — 파일의 F32 값 그대로). 동적 탭 a [T][헤드 · n]
    (lag 0 이 지금 토큰 — 1 절의 행렬곱)이 있으면 탭마다 w′_j = w_j + a_(n−1−j)(더하기 하나 — 채널은 그 헤드의 탭). 4.10 의 합성곱 체인
    (s = w′₀ · y_(t−n+1), s ← 곱해더하기(w′_j, y_(t−n+1+j), s)), 결과 = (y_t + s) · c(c = 역제곱근상수(n · (동적이면 2) + 1)).
    t 앞의 행은 상태(그 시퀀스의 앞 n − 1 행 — 처음 0). → (결과 [T][채널], 새 상태 [n − 1][채널])."""
    y = np.asarray(y, f32)
    T, Cn = y.shape
    w = np.asarray(w, f32)
    n = w.shape[1]
    yp = np.concatenate([np.zeros((n - 1, Cn), f32) if 상태 is None else np.asarray(상태, f32), y], 0)
    ww = np.broadcast_to(w[None], (T, Cn, n))
    if 동적 is not None:
        a = np.asarray(동적, f32).reshape(T, 헤드, n)[:, :, ::-1]
        ww = 더(ww, np.repeat(a, Cn // 헤드, axis=1))
    s = 곱(ww[:, :, 0], yp[0:T])
    for j in range(1, n):
        s = fma32(np.ascontiguousarray(ww[:, :, j]), yp[j:j + T], s)
    c = 역제곱근상수(n * (2 if 동적 is not None else 1) + 1)
    return 곱(더(y, s), c), yp[T:T + n - 1].copy()


def SITU(g, u, 베타, 선베타):
    """계약 4.15 — 전문가의 활성 SITU = β tanh(g/β) σ(g) · λ tanh(u/λ): a = 소프트캡(g, β)(4.12 의 식), s = a · σ(g)(곱 하나 — σ 는 4.9),
    b = 소프트캡(u, λ)(λ ≤ 0 이면 u 그대로), 결과 = s · b(곱 하나). β · 2β · λ · 2λ 는 짧은실수로 정확해야 한다."""
    s = 곱(소프트캡(g, 베타), 시그모이드(g))
    b = 소프트캡(u, 선베타) if 선베타 > 0 else np.asarray(u, f32)
    return 곱(s, b)


# ── 0.26.0 26-1 — 계약 4.16: Qwen4(구조 qwen4exp — 문서/0.26.0.md) ───────────────────────────────────────────────────────────────────
# 하이퍼커넥션(잔차 흐름 여럿)의 정규화 · 섞기 · 주입, QSA(희소 어텐션)의 블록 키 · 인덱서 점수 · 고르기(어텐션 의 선택), n-gram 임베딩의
# 해시 · 게이트 · 간격 있는 합성곱. 행렬곱은 1 절(16비트 블록 행렬 — 인덱서의 q · k 투영은 1.3), 그 밖은 짧은실수 연산(규칙 R)의 차례를 정한다.

def 흐름정규화(x, w, 흐름, eps=1e-6):
    """계약 4.16 1 — 잔차 흐름 s(0 … 흐름 − 1)마다 4.1 의 RMSNorm(너비 D = 열 수 / 흐름, 가중치는 w 의 s 번째 D 칸 — GGUF 의 값 그대로,
    변환기가 1 + w 로 접어 둔 것). x [행][흐름 · D] → 같은 꼴."""
    x, w = np.asarray(x, f32), np.asarray(w, f32)
    D = x.shape[1] // 흐름
    return np.concatenate([rms정규화(x[:, s * D:(s + 1) * D], w[s * D:(s + 1) * D], eps) for s in range(흐름)], 1)


def 흐름섞기(n, g, 흐름):
    """계약 4.16 2 — 흐름 섞기: p = g₀ · n₀(곱), s = 1 … 흐름 − 1 차례로 p ← 곱해더하기(g_s, n_s, p), 결과 = p · (1/흐름)(곱 하나 — 흐름 4 면
    정확). n(정규화한 흐름) · g(σ 를 지난 게이트) [행][흐름 · D] → [행][D]."""
    n, g = np.asarray(n, f32), np.asarray(g, f32)
    D = n.shape[1] // 흐름
    p = 곱(g[:, :D], n[:, :D])
    for s in range(1, 흐름):
        p = fma32(g[:, s * D:(s + 1) * D], n[:, s * D:(s + 1) * D], p)
    return 곱(p, f32(1.0 / 흐름))


def 흐름주입무게(z, 흐름):
    """계약 4.16 3 — 주입 무게 w = 2 · σ(z · (1/흐름))(곱 · 4.9 의 σ · 곱 — 흐름 4 의 1/4 와 2 는 정확). z [행][흐름] → [행][흐름]."""
    return 곱(시그모이드(곱(z, f32(1.0 / 흐름))), f32(2))


def 흐름더하기(x, y, w, 흐름):
    """계약 4.16 4 — 블록 출력 y 를 흐름마다 x_s ← 곱해더하기(w_s, y, x_s)(원소마다 하나). x [행][흐름 · D], y [행][D], w [행][흐름]."""
    x, y, w = np.asarray(x, f32), np.asarray(y, f32), np.asarray(w, f32)
    D = y.shape[1]
    return np.concatenate([fma32(np.broadcast_to(w[:, s:s + 1], y.shape), y, x[:, s * D:(s + 1) * D]) for s in range(흐름)], 1)


def 블록평균(k, 블록=4):
    """계약 4.16 5 — QSA 의 블록 키: 원래 키 k [T][d] 의 다 찬 블록 b(토큰 블록 · b … 블록 · b + 블록 − 1)마다 a = k₀ + k₁(더하기 하나), 그다음
    토큰 차례로 a ← a + k_j, 결과 = a · (1/블록)(곱 하나 — 블록 4 면 정확). 덜 찬 마지막 블록은 만들지 않는다. → [⌊T/블록⌋][d]."""
    k = np.asarray(k, f32)
    B = k.shape[0] // 블록
    kb = k[:B * 블록].reshape(B, 블록, -1)
    a = 더(kb[:, 0], kb[:, 1])
    for j in range(2, 블록):
        a = 더(a, kb[:, j])
    return 곱(a, f32(1.0 / 블록))


def QSA점수(q, kb, 헤드, hd=128):
    """계약 4.16 6 — 인덱서의 점수: 질의 q [T][헤드 · hd](헤드마다 RMSNorm · RoPE 를 지난 것)와 블록 키 kb [B][hd](블록평균 → RMSNorm → 블록
    첫 위치의 RoPE)를 2 절의 자리 둘(16비트 블록 — 블록 32 마다 지수)로 바꿔, 헤드 h 마다 9단계 계약 1 의 점수 식(블록 32 의 정확한 정수 합 →
    반올림 하나, × 2^(E_q − 13) · 2^(E_k − 13) — 블록 b 오름차순의 곱 · 곱해더하기) s_h. r_h = s_h > 0 이면 s_h, 아니면 +0(ReLU), 헤드 차례의
    더하기 r = r₀ + r₁ + …, 결과 = r · 점수눈금(hd)(곱 하나 — hd 128 은 fp32(1/√128)). → [T][B]."""
    q, kb = np.asarray(q, f32), np.asarray(kb, f32)
    T, B = q.shape[0], kb.shape[0]
    Dk, Ek = 자리로(kb, 2)
    nk, Pk = Dk[1] * 256 + Dk[0], 거듭제곱(Ek)
    r = None
    for h in range(헤드):
        Dq, Eq = 자리로(np.ascontiguousarray(q[:, h * hd:(h + 1) * hd]), 2)
        nq, Pq = Dq[1] * 256 + Dq[0], 거듭제곱(Eq)
        s = None
        for b in range(hd // 32):
            sl = slice(32 * b, 32 * b + 32)
            u = (nq[:, sl] @ nk[:, sl].T).astype(f32)                  # 정확한 정수 합 → 반올림 하나
            부분 = 곱(u, Pq[:, b][:, None])                              # 정확
            s = 곱(부분, np.broadcast_to(Pk[:, b][None, :], 부분.shape)) if b == 0 else \
                fma32(부분, np.broadcast_to(Pk[:, b][None, :], 부분.shape), s)
        rh = np.where(s > 0, s, f32(0)).astype(f32)
        r = rh if r is None else 더(r, rh)
    return 곱(r, 점수눈금(hd)) if B else np.zeros((T, 0), f32)


def QSA고르기(점수, 위치, 키수, 블록=4, 예산=2048):
    """계약 4.16 7 — QSA 의 고르기: 행(위치 p)마다 다 찬 블록 b < c = ⌊(p + 1)/블록⌋ 가운데 점수의 내림차순 앞 예산/블록 개(같은 점수면 작은
    번호 먼저 — 4.11 의 3 과 같은 규칙. c 가 예산/블록 이하면 모두)의 토큰과, 덜 찬 블록의 토큰 [블록 · c, p]. 위치 p 까지의 토큰이
    예산 + 블록 − 1 개 이하면 모든 키다(보통 어텐션과 같다). 점수 [T][B ≥ c] · 위치 [T] → 고른 키 [T][키수] bool(어텐션 의 선택)."""
    점수 = np.asarray(점수, f32)
    위치 = np.asarray(위치, np.int64)
    고른 = np.zeros((len(위치), 키수), bool)
    한도 = 예산 // 블록
    for i, p in enumerate(위치):
        c = (int(p) + 1) // 블록
        if c <= 한도:
            고른[i, :p + 1] = True
            continue
        bs = np.argsort(-점수[i, :c], kind="stable")[:한도]
        고른[i, (bs[:, None] * 블록 + np.arange(블록)[None, :]).reshape(-1)] = True
        고른[i, c * 블록:p + 1] = True
    return 고른


def 엔그램행(토큰, 앞토큰, 곱수, 시작, 크기, eos, 헤드):
    """계약 4.16 8 — n-gram 임베딩의 행(llama.cpp 의 llm_graph_input_qwen4exp_ple · transformers 의 Qwen4ExpTextNGramEmbedding 과 같은 정수 식):
    행 p 의 문맥 c₀ = 토큰_p, c_j = 토큰_(p−j)(j = 1 … n − 1, n = 곱수의 수) — 앞으로 가다 EOS 를 만나면 그 칸과 그 앞은 모두 EOS(행 자신의 EOS 는
    끊지 않는다), 시퀀스의 처음 앞은 앞토큰(처음에는 EOS). 차수 m = 2 … n 마다 h = (c₀ · 곱수₀) XOR … XOR (c_(m−1) · 곱수_(m−1))(64 비트 부호 없는
    곱 — 파일의 곱수는 곱이 2⁶³ 을 넘지 않게 골라져 있다), 헤드 i = (m − 2) · 헤드 + g(g < 헤드)의 행 = h mod 크기_i + 시작_i.
    토큰 [T] · 앞토큰 [n − 1](이 시퀀스의 앞 토큰 — 오래된 것부터) → (행 [T][(n − 1) · 헤드] int64, 새 앞토큰)."""
    곱수 = [int(x) for x in 곱수]
    n = len(곱수)
    역사 = [int(x) for x in 앞토큰] + [int(x) for x in 토큰]
    행 = np.zeros((len(토큰), (n - 1) * 헤드), np.int64)
    M = (1 << 64) - 1
    for i in range(len(토큰)):
        p = n - 1 + i
        c = [역사[p]]
        끊김 = False
        for j in range(1, n):
            t = 역사[p - j]
            끊김 = 끊김 or t < 0 or t == eos
            c.append(eos if 끊김 else t)
        for m in range(2, n + 1):
            h = (c[0] * 곱수[0]) & M
            for j in range(1, m):
                h ^= (c[j] * 곱수[j]) & M
            for g in range(헤드):
                ii = (m - 2) * 헤드 + g
                행[i, ii] = h % int(크기[ii]) + int(시작[ii])
    return 행, 역사[len(역사) - (n - 1):]


def _가닥곱합(a, b):
    """_가닥합 의 두 벡터 판 — 가닥 t 의 부분합 Σ_{c ≡ t (mod 256), c 오름차순} a_c · b_c(곱 · 더하기마다 반올림), 128 부터 반씩 접기. [행][D] → [행]."""
    R, D = a.shape
    p = np.zeros((R, 256), f32)
    with np.errstate(over="ignore"):
        for c0 in range(0, D, 256):
            n = min(256, D - c0)
            p[:, :n] = 더(p[:, :n], 곱(a[:, c0:c0 + n], b[:, c0:c0 + n]))
    접기 = 128
    while 접기 > 0:
        p[:, :접기] = 더(p[:, :접기], p[:, 접기:2 * 접기])
        접기 //= 2
    return p[:, 0]


def PLE게이트(키, 질의, 흐름):
    """계약 4.16 9 — n-gram 임베딩의 흐름 게이트: 흐름 s 마다 z_s = _가닥곱합(키_s, 질의_s) · 역제곱근상수(D)(곱 하나 — D = 열 수 / 흐름),
    a = 제곱근(max(|z|, fp32(10⁻⁶))), u = z > 0 이면 a, z < 0 이면 −a, z = ±0 이면 +0, 게이트 = σ(u)(4.9). 키 · 질의 [행][흐름 · D] → [행][흐름]."""
    키, 질의 = np.asarray(키, f32), np.asarray(질의, f32)
    D = 키.shape[1] // 흐름
    c = 역제곱근상수(D)
    z = np.stack([곱(_가닥곱합(키[:, s * D:(s + 1) * D], 질의[:, s * D:(s + 1) * D]), c) for s in range(흐름)], 1)
    a = 제곱근(np.maximum(np.abs(z), f32(1e-6)).astype(f32))
    u = np.where(z > 0, a, np.where(z < 0, -a, f32(0))).astype(f32)
    return 시그모이드(u)


def 팽창합성곱(r, w, 간격, 상태=None):
    """계약 4.16 10 — 채널마다 탭 K 의 인과 합성곱, 탭 사이 간격 간격(n-gram 임베딩 — 간격 = n-gram 크기): w [채널][K](칸 0 이 가장 오래된
    토큰 — GGUF 의 값), y = w₀ · r_(t−(K−1)·간격)(곱), j = 1 … K − 1 차례로 y ← 곱해더하기(w_j, r_(t−(K−1−j)·간격), y)(4.10 2 의 차례 — 간격 1 이면
    합성곱4 와 같다). t 앞의 행은 상태(그 시퀀스의 앞 (K − 1) · 간격 행 — 처음 0). r [T][채널] → (y [T][채널], 새 상태 [(K − 1) · 간격][채널])."""
    r, w = np.asarray(r, f32), np.asarray(w, f32)
    T, Cn = r.shape
    K = w.shape[1]
    S = (K - 1) * 간격
    rp = np.concatenate([np.zeros((S, Cn), f32) if 상태 is None else np.asarray(상태, f32), r], 0)
    y = 곱(np.broadcast_to(w[None, :, 0], (T, Cn)), rp[0:T])
    for j in range(1, K):
        y = fma32(np.broadcast_to(w[None, :, j], (T, Cn)), rp[j * 간격:j * 간격 + T], y)
    return y, rp[T:T + S].copy()
