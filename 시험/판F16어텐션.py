#!/usr/bin/env python3
"""GeulPUv2 텐서 코어 어텐션 A3-1 — 계약 2.3 의 프롬프트 길 판(커널/생성F16어텐션.gl — 커널생성 qwen3큰 W16 4096 32 8 12288 151936 <출력.gl>
--빠른 --BF16 --F16어텐션)을 CPU 참조(계약/정수계약.py 의 rope · F16로 · 어텐션F16)와 비트까지, 그리고 Qwen3-8B 의 프롬프트 8,192(청크 512)의
어텐션 시간(문서/텐서코어어텐션.md 'A3-1 — 판단 기준').

  python3 시험/판F16어텐션.py <F16 모듈 ptx> <출력.json> [--정수 <같은 모양의 --빠른 --BF16 모듈 ptx>] [--변형 <이름>=<ptx> …] [--계열 H|A]
      [--일꾼 N] [--비트만] [--속도만]

--변형: 속도 진단(커널생성 --F16진단 무올리기 · 올리기만 · 값기다림 — 같은 이름 · 인자)의 모듈도 같은 차례로 잰다. 속도는 어텐션 커널 · 접기 커널을
  따로도 적는다(이벤트 셋).
A3-2(생성 길 — --프롬프트만 이 없으면): 비트에 한 요청의 생성 판(타일 판 + 접기, 칸 판) 대 프롬프트 길의 같은 행(fp32 · bf16) · CPU 참조와, 표 스텝
  (행 64 — 앞쪽 그룹 있음 · 없음 × 타일 판 넷표 · 넷표4 × 격자 × 접기 넓표 · 표)의 bf16 대 프롬프트 길. 속도에 표 스텝 어텐션(행 1 · 8 · 64 ×
  깊이 640 · 2,048 · 8,192 — 앞쪽 그룹 + 타일 + 접기) — --정수 와 견준 비(문턱 1.02).

비트:
  (가) RoPEKV정수로(청크마다) · RoPEKV정수로표(행 둘, 슬롯 엇갈림)의 q · 키 · 값 F16 = CPU(rope → F16로), KV 칸은 키 [KV머리][반쪽 2][위치][64] ·
       값 [KV머리][키 블록][d 128][32] 배치.
  (나) 글 둘(슬롯 0 · 1, 길이 8,212)을 청크 차례(위치시작 0 · 448 · 512 · 1,000 · 1,100 · … · 7,700 — 묶음안행수 1 · 64 · 100 · 448 · 488 · 512 …)
       로 RoPEKV → 정수어텐션묶음 → 정수묶음접기짧은. 청크마다 첫 행 · 끝 행 · 무작위 한 행과 글 B 의 짧은 앞부분(행 0 ~ 1,099)의 머리 넷 모두를
       CPU 의 어텐션F16(계열)과 견준다(머리 32 — 고른 행).
  (다) 칸 판(RoPEKV정수로칸 · 정수어텐션묶음칸 · 정수묶음접기칸) = 보통 판, 정수묶음접기(bf16) = BF16로(정수묶음접기짧은).
  (라) F16 넘침: 키 하나가 70,000 인 행이 오류 칸(__geul_err 의 비트 값 4)을 켜고, 보통 입력은 켜지 않는다.
속도: 글 A 의 KV 로 청크 16 개(위치시작 512c, 행 512)의 정수어텐션묶음 + 정수묶음접기 시간(CUDA 이벤트 — 데우기 하나 뒤 다섯 번의 중앙값)의
  합 × 층 36. --정수 를 주면 그 모듈(지금의 정수 어텐션)도 같은 차례로.
마지막 줄 "비트 … · 모두 같음: True|False".
"""
import ctypes
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "계약"))
sys.path.insert(0, HERE)
import 쿠다드라이버 as G          # noqa: E402
import 정수계약 as C        # noqa: E402

f32 = np.float32
u64, i64 = G.c_u64, G.c_i64
H, KVH, HD = 32, 8, 128
AW = H * HD
QKV = AW + 2 * HD * KVH
최대길이 = 9216
SH = HD + 4
글길이 = 8212
이름들 = ["RoPEKV정수로", "RoPEKV정수로칸", "RoPEKV정수로표", "정수어텐션묶음", "정수어텐션묶음칸", "정수묶음접기", "정수묶음접기짧은", "정수묶음접기칸"]
생성이름들 = ["정수조각어텐션", "정수조각어텐션칸", "정수조각어텐션넷", "정수조각어텐션넷칸", "정수조각어텐션넷표", "정수조각어텐션넷표4",
          "정수조각어텐션묶음표", "정수조각어텐션넷묶음표", "정수조각접기", "정수조각접기짧은", "정수조각접기넓", "정수조각접기칸", "정수조각접기넓칸",
          "정수조각접기넓표", "정수조각접기표"]
조각수 = 최대길이 // 64


def 떼기(ptx, 이름들):
    """PTX 모듈의 머리(첫 진입 함수 앞)와 고른 커널의 진입 함수만(판BF16.py 의 떼기 와 같다)."""
    글 = ptx.decode("ascii")
    조각 = re.split(r"(?m)^(?=\.visible \.entry )", 글)
    기호들 = {"_G" + n.encode("utf-8").hex() for n in 이름들}
    고른 = [f for f in 조각[1:] if re.match(r"\.visible \.entry (\S+)\(", f).group(1) in 기호들]
    assert len(고른) == len(기호들), (len(고른), len(기호들))
    머리 = 조각[0] + "".join(re.findall(r"(?m)^\.extern \.shared[^\n]*\n", 글))
    return (머리 + "".join(고른)).encode("ascii")


class 판:
    def __init__(self, dr, ptx):
        self.dr, self.cu = dr, dr.cu
        self.mod = dr.모듈(떼기(open(ptx, "rb").read(), 이름들 + 생성이름들))
        self.fn = {}
        p, n = u64(), ctypes.c_size_t()
        self.err = None
        if dr.cu.cuModuleGetGlobal_v2(ctypes.byref(p), ctypes.byref(n), self.mod, b"__geul_err") == 0:
            self.err = p.value

    def 띄우기(self, 이름, grid, block, params):
        if 이름 not in self.fn:
            self.fn[이름] = self.dr.함수(self.mod, 이름)
        ps = [u64(v) if 참조 else i64(v) for 참조, v in params]
        args = (ctypes.c_void_p * len(ps))(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in ps])
        rr = self.cu.cuLaunchKernel(self.fn[이름], grid[0], grid[1], 1, block, 1, 1, 0, None, args, None)
        assert rr == 0, (이름, rr)

    def 오류(self, 지우기=True):
        if self.err is None:
            return None
        self.dr.맞추기()
        v = self.dr.내리기(self.err, np.zeros(1, np.int32))[0]
        if 지우기:
            self.dr.올리기(self.err, np.zeros(1, np.int32))
        return int(v)


class 칸들:
    """GPU 버퍼 — 행 최대 Mmax(글 둘)."""
    def __init__(self, dr, Mmax):
        self.dr = dr
        self.x = dr.할당(Mmax * QKV * 4)
        self.q = dr.할당(Mmax * AW * 2)
        self.qi = dr.할당(((AW // 32) * 2 + 8) * (Mmax + 63) // 64 * 64 * 4)
        self.kc = dr.할당(2 * KVH * 2 * 최대길이 * 128)
        self.vc = dr.할당(2 * KVH * 2 * 최대길이 * 128)
        self.ke = dr.할당(2 * KVH * 최대길이 * 4)
        self.ve = dr.할당(2 * KVH * 최대길이 * 4)
        self.묶음칸 = dr.할당(Mmax * H * ((최대길이 + 1023) // 1024) * SH * 4)
        self.out = dr.할당(Mmax * AW * 4)
        self.bf = dr.할당(Mmax * AW * 2)
        self.cos = self.sin = 0
        self.걸음 = dr.할당(64)
        self.위치표 = dr.할당(64 * 8)
        self.슬롯표 = dr.할당(64 * 8)
        self.먼표 = dr.할당(128 * 8)
        self.조각칸 = dr.할당(64 * H * 조각수 * SH * 4)

    def kv(self):
        return [(1, self.kc), (1, self.vc), (1, self.ke), (1, self.ve)]


def rope_kv(판_, 칸, M, m, 시작, 칸판=False):
    위치 = (0, 시작) if not 칸판 else (1, 칸.걸음)
    if 칸판:
        칸.dr.올리기(칸.걸음, np.array([시작], np.int64))
    판_.띄우기("RoPEKV정수로칸" if 칸판 else "RoPEKV정수로", ((QKV // 32 + 31) // 32, M), 256,
             [(1, 칸.x), (1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.cos), (1, 칸.sin), (0, M), (0, m), 위치, (0, 최대길이)])


def 어텐션(판_, 칸, M, m, 시작, 문장수, 칸판=False, 짧은=True):
    묶 = (시작 + m - 1) // 1024 + 1
    위치 = (0, 시작) if not 칸판 else (1, 칸.걸음)
    if 칸판:
        칸.dr.올리기(칸.걸음, np.array([시작], np.int64))
    판_.띄우기("정수어텐션묶음칸" if 칸판 else "정수어텐션묶음", ((m + 63) // 64 * H * 묶, 문장수), 128,
             [(1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.묶음칸), (0, M), (0, m), 위치, (0, 최대길이)])
    if 칸판:
        판_.띄우기("정수묶음접기칸", (H, M), 128, [(1, 칸.묶음칸), (1, 칸.qi), (1, 칸.bf), (0, M), (0, m), 위치, (0, 최대길이)])
    elif 짧은:
        판_.띄우기("정수묶음접기짧은", (H, M), 128, [(1, 칸.묶음칸), (1, 칸.out), (0, M), (0, m), 위치, (0, 최대길이)])
    else:
        판_.띄우기("정수묶음접기", (H, M), 128, [(1, 칸.묶음칸), (1, 칸.qi), (1, 칸.bf), (0, M), (0, m), 위치, (0, 최대길이)])


def 글만들기(r, n):
    """qkv 짧은실수 [n][QKV]: q · k 는 머리마다 크기가 다르다(0.3 ~ 2.5 — 점수의 폭이 넓은 머리와 좁은 머리), 값은 표준 정규. 몇 칸은 F16 의
    비정규수 쪽(|x| < 6 · 10⁻⁵)과 큰 값(± 200 ~ 3,000)."""
    x = r.standard_normal((n, QKV)).astype(f32)
    크기 = np.concatenate([np.repeat(r.uniform(0.3, 2.5, H), HD), np.repeat(r.uniform(0.3, 2.5, KVH), HD), np.ones(KVH * HD)]).astype(f32)
    x *= 크기[None, :]
    k = r.random(x.shape)
    x[k < 0.01] *= f32(3e-5)
    x[(k >= 0.01) & (k < 0.0105)] *= f32(500.0)
    return x


def cpu_qkv(x, 위치, cos, sin):
    """CPU 의 RoPE → F16 비트: q [n][H][HD] · k · v [n][KVH][HD] (uint16)."""
    n = x.shape[0]
    q = x[:, :AW].reshape(n, H, HD)
    k = x[:, AW:AW + KVH * HD].reshape(n, KVH, HD)
    v = x[:, AW + KVH * HD:].reshape(n, KVH, HD)
    qr = np.stack([C.rope(q[:, h], cos, sin, 위치) for h in range(H)], 1)
    kr = np.stack([C.rope(k[:, h], cos, sin, 위치) for h in range(KVH)], 1)
    return C.F16로(qr), C.F16로(kr), C.F16로(v)


def kv배치읽기(dr, 칸, 슬롯, n):
    """GPU 의 KV 칸 → (키 [n][KVH][HD], 값 [n][KVH][HD]) uint16 — 배치 키 [KV머리][반쪽 2][위치][64] · 값 [KV머리][블록][d][32]."""
    kc = dr.내리기(칸.kc, np.zeros(2 * KVH * 2 * 최대길이 * 64, np.uint16)).reshape(2 * KVH, 2, 최대길이, 64)
    vc = dr.내리기(칸.vc, np.zeros(2 * KVH * 최대길이 * 128, np.uint16)).reshape(2 * KVH, 최대길이 // 32, 128, 32)
    k = kc[슬롯 * KVH:(슬롯 + 1) * KVH, :, :n, :].transpose(2, 0, 1, 3).reshape(n, KVH, HD)
    v = vc[슬롯 * KVH:(슬롯 + 1) * KVH].transpose(0, 1, 3, 2).reshape(KVH, -1, HD)[:, :n].transpose(1, 0, 2)
    return k, v


def _참조머리(인자):
    q, k, v, 행들, 계열 = 인자
    return C.어텐션F16(q, k, v, 계열=계열, 행들=행들)


def 참조(q16, k16, v16, 행들, 계열, 일꾼):
    """글 하나의 고른 행 — 머리 32 의 CPU 어텐션F16 → [len(행들)][AW] 짧은실수."""
    qf, kf, vf = (C.f16값(a).astype(f32) for a in (q16, k16, v16))
    일 = [(qf[:, h], kf[:, h // (H // KVH)], vf[:, h // (H // KVH)], 행들, 계열) for h in range(H)]
    with ProcessPoolExecutor(일꾼) as ex:
        결과 = list(ex.map(_참조머리, 일))
    return np.concatenate(결과, 1)


def 비트차(a, b):
    return int(np.count_nonzero(np.asarray(a, f32).view(np.uint32) != np.asarray(b, f32).view(np.uint32)))


def 청크차례():
    """위치시작 0 · 448 · 512 · 1,000 · 1,100 · 1,612 · 2,048 · 2,049 · 2,561 · … · 7,681 · 7,700 — 묶음안행수 448 · 64 · 488 · 100 · 512 · 436 · 1 · 512 … · 19 · 512."""
    s = [0, 448, 512, 1000, 1100, 1612, 2048, 2049]
    while s[-1] + 512 <= 7700:
        s.append(s[-1] + 512)
    s += [7700, 글길이]
    return [(a, b - a) for a, b in zip(s[:-1], s[1:])]


def 비트(dr, 판_, 계열, 일꾼, 결과):
    r = np.random.default_rng(2310)
    cos, sin = C.rope표(최대길이, theta=1e6, hd=HD)
    칸 = 칸들(dr, 2 * 512)
    칸.cos, 칸.sin = dr.할당(cos.nbytes), dr.할당(sin.nbytes)
    dr.올리기(칸.cos, cos)
    dr.올리기(칸.sin, sin)
    X = [글만들기(r, 글길이), 글만들기(r, 글길이)]
    위치 = np.arange(글길이)
    t0 = time.time()
    CPU = [cpu_qkv(x, 위치, cos, sin) for x in X]
    print(f"CPU rope · F16 {time.time() - t0:.0f} 초", flush=True)
    출력 = [np.zeros((글길이, AW), f32), np.zeros((글길이, AW), f32)]
    q다름 = 0
    판_.오류()
    for 시작, m in 청크차례():
        M = 2 * m
        dr.올리기(칸.x, np.concatenate([X[0][시작:시작 + m], X[1][시작:시작 + m]]))
        rope_kv(판_, 칸, M, m, 시작)
        dr.맞추기()
        qg = dr.내리기(칸.q, np.zeros(M * AW, np.uint16)).reshape(2, m, H, HD)
        q다름 += sum(int(np.count_nonzero(qg[s] != CPU[s][0][시작:시작 + m])) for s in range(2))
        어텐션(판_, 칸, M, m, 시작, 2)
        dr.맞추기()
        o = dr.내리기(칸.out, np.zeros(M * AW, f32)).reshape(2, m, AW)
        출력[0][시작:시작 + m], 출력[1][시작:시작 + m] = o[0], o[1]
    오류0 = 판_.오류()
    kv다름 = 0
    for s in range(2):
        k, v = kv배치읽기(dr, 칸, s, 글길이)
        kv다름 += int(np.count_nonzero(k != CPU[s][1])) + int(np.count_nonzero(v != CPU[s][2]))
    결과["가 RoPEKV — q · 키 · 값 F16 대 CPU"] = {"청크": len(청크차례()), "q 다른 칸": q다름, "KV 다른 칸": kv다름,
                                           "q 칸": 2 * 글길이 * AW, "KV 칸": 2 * 2 * 글길이 * KVH * HD, "오류 칸(보통 입력)": 오류0}
    print(f"가 q 다름 {q다름} · KV 다름 {kv다름} · 오류 {오류0}", flush=True)
    # (나) 고른 행 — 청크마다 첫 · 끝 · 무작위 하나(글 A), 글 B 는 앞 1,100 행 모두(머리 32 — CPU 시간)
    행A = sorted({x for 시작, m in 청크차례() for x in (시작, 시작 + m - 1, int(r.integers(시작, 시작 + m)))})
    t0 = time.time()
    참A = 참조(CPU[0][0], CPU[0][1], CPU[0][2], 행A, 계열, 일꾼)
    print(f"참조 A ({len(행A)} 행) {time.time() - t0:.0f} 초", flush=True)
    t0 = time.time()
    행B = list(range(0, 1100))
    n = 1100
    참B = 참조(CPU[1][0][:n], CPU[1][1][:n], CPU[1][2][:n], 행B, 계열, 일꾼)
    print(f"참조 B ({len(행B)} 행) {time.time() - t0:.0f} 초", flush=True)
    다A, 다B = 비트차(출력[0][행A], 참A), 비트차(출력[1][행B], 참B)
    보기 = []
    if 다A:
        i = np.argwhere(출력[0][행A].view(np.uint32) != 참A.view(np.uint32))[:5]
        보기 = [{"행": int(행A[a]), "칸": int(b), "GPU": f"{출력[0][행A][a, b]:.9g}", "참조": f"{참A[a, b]:.9g}"} for a, b in i]
    결과["나 프롬프트 어텐션(청크) 대 어텐션F16"] = {"글 A 행": len(행A), "글 A 다른 칸": 다A, "글 B 행(0 ~ 1,099)": len(행B), "글 B 다른 칸": 다B,
                                            "칸": (len(행A) + len(행B)) * AW, "보기": 보기}
    print(f"나 다른 칸 A {다A} / {len(행A) * AW} · B {다B} / {len(행B) * AW}", flush=True)
    # (다) 칸 판 = 보통 판(청크 [1000, 1100) · [7700, 8212)), bf16 출력 = BF16로(짧은 출력)
    칸다름, bf다름 = 0, 0
    for 시작, m in ((1000, 100), (7700, 512)):
        M = 2 * m
        dr.올리기(칸.x, np.concatenate([X[0][시작:시작 + m], X[1][시작:시작 + m]]))
        rope_kv(판_, 칸, M, m, 시작, 칸판=True)
        어텐션(판_, 칸, M, m, 시작, 2, 칸판=True)
        dr.맞추기()
        bf칸 = dr.내리기(칸.bf, np.zeros(M * AW, np.uint16)).reshape(2, m, AW)
        어텐션(판_, 칸, M, m, 시작, 2, 짧은=False)
        dr.맞추기()
        bf = dr.내리기(칸.bf, np.zeros(M * AW, np.uint16)).reshape(2, m, AW)
        칸다름 += int(np.count_nonzero(bf칸 != bf))
        for s in range(2):
            bf다름 += int(np.count_nonzero(bf[s] != C.BF16로(출력[s][시작:시작 + m])))
        k, v = kv배치읽기(dr, 칸, 0, 글길이)
        칸다름 += int(np.count_nonzero(k != CPU[0][1])) + int(np.count_nonzero(v != CPU[0][2]))
    결과["다 칸 판 = 보통 판 · bf16 출력 = BF16로(짧은)"] = {"칸 판 다른 칸": 칸다름, "bf16 다른 칸": bf다름}
    print(f"다 칸 판 다름 {칸다름} · bf16 다름 {bf다름}", flush=True)
    # (가) 표 판: 행 둘(글 A 위치 8,212 → 슬롯 1, 글 B 위치 8,213 → 슬롯 0)
    xs = 글만들기(r, 2)
    dr.올리기(칸.x, xs)
    dr.올리기(칸.위치표, np.array([글길이, 글길이 + 1], np.int64))
    dr.올리기(칸.슬롯표, np.array([1, 0], np.int64))
    판_.띄우기("RoPEKV정수로표", ((QKV // 32 + 31) // 32, 2), 256,
             [(1, 칸.x), (1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.cos), (1, 칸.sin), (0, 2), (0, 1), (1, 칸.위치표), (1, 칸.슬롯표), (0, 최대길이)])
    dr.맞추기()
    표다름 = 0
    for i, (슬롯, p) in enumerate(((1, 글길이), (0, 글길이 + 1))):
        cq, ck, cv = cpu_qkv(xs[i:i + 1], np.array([p]), cos, sin)
        k, v = kv배치읽기(dr, 칸, 슬롯, p + 1)
        표다름 += int(np.count_nonzero(k[p] != ck[0])) + int(np.count_nonzero(v[p] != cv[0]))
        qg = dr.내리기(칸.q, np.zeros(2 * AW, np.uint16)).reshape(2, H, HD)
        표다름 += int(np.count_nonzero(qg[i] != cq[0]))
    결과["가 RoPEKV정수로표(행 둘 · 슬롯 엇갈림)"] = {"다른 칸": 표다름}
    print(f"가 표 판 다름 {표다름}", flush=True)
    # (라) 넘침: 행 하나의 값 원소 하나를 70,000 으로(값은 돌리지 않아 그대로 F16 로 간다)
    xo = 글만들기(r, 1)
    xo[0, AW + KVH * HD + 5] = f32(70000.0)
    dr.올리기(칸.x, xo)
    판_.오류()
    rope_kv(판_, 칸, 1, 1, 9000)
    오류1 = 판_.오류()
    xo[0, AW + KVH * HD + 5] = f32(1.0)
    dr.올리기(칸.x, xo)
    rope_kv(판_, 칸, 1, 1, 9000)
    오류2 = 판_.오류()
    결과["라 F16 넘침 — 오류 칸"] = {"넘친 입력": 오류1, "보통 입력": 오류2}
    print(f"라 오류 칸 넘침 {오류1} · 보통 {오류2}", flush=True)
    생성같음 = 생성비트(dr, 판_, 칸, CPU, 출력, 참A, 행A, 참B, 결과, r) if "--프롬프트만" not in sys.argv else True
    같음 = (q다름 == 0 and kv다름 == 0 and 다A == 0 and 다B == 0 and 칸다름 == 0 and bf다름 == 0 and 표다름 == 0 and
          오류0 == 0 and 오류1 is not None and (오류1 & 4) != 0 and 오류2 == 0 and 생성같음)
    결과["비트 모두 같음"] = 같음
    dr.놓기()
    return 같음


슬롯바이트 = KVH * 2 * 최대길이 * 128          # 키(값도 같다) 칸의 슬롯 하나


def 먼표만들기(위치들, 슬롯들, 한=1024, 넷묶음=True):
    """엔진표.gl 의 표걸음 과 같은 규칙: 연속 행(같은 슬롯 · 이어진 위치)마다 첫 위치 p ≥ 한 이고 가상 행 ≤ 64 면 앞쪽 그룹 p / 1024 개 —
    [b] 는 행 b 의 앞쪽 그룹 수, [64 + 첫 행] 은 연속 행 수."""
    B = len(위치들)
    먼 = np.zeros(128, np.int64)
    첫 = 0
    while 첫 < B:
        n = 1
        for k in range(첫 + 1, B):
            if 슬롯들[k] == 슬롯들[첫] and 위치들[k] == 위치들[첫] + (k - 첫):
                n += 1
            else:
                break
        VR = (H // KVH) * n
        묶 = int(위치들[첫]) // 1024 if (VR <= 64 and (VR > 16 or 넷묶음) and 위치들[첫] >= 한) else 0
        먼[첫:첫 + n] = 묶
        if 묶 > 0:
            먼[64 + 첫] = n
        첫 += n
    return 먼


def 조각띄움(판_, 칸, 이름, n, p0, 슬롯, 걸음=False):
    kv = [(1, 칸.kc + 슬롯 * 슬롯바이트), (1, 칸.vc + 슬롯 * 슬롯바이트), (1, 칸.ke), (1, 칸.ve)]
    위치 = (1, 칸.걸음) if 걸음 else (0, p0)
    판_.띄우기(이름, (조각수, KVH), 128, [(1, 칸.q), (1, 칸.qi)] + kv + [(1, 칸.조각칸), (0, n), (0, n), 위치, (0, 최대길이)])


def 접기띄움(판_, 칸, 이름, n, p0, 걸음=False):
    위치 = (1, 칸.걸음) if 걸음 else (0, p0)
    T = 1024 if "넓" in 이름 else 128
    출력 = [(1, 칸.out)] if 이름.endswith("짧은") else [(1, 칸.qi), (1, 칸.bf)]
    판_.띄우기(이름, (H, n), T, [(1, 칸.조각칸)] + 출력 + [(0, n), (0, n), 위치, (0, 최대길이)])


def 생성비트(dr, 판_, 칸, CPU, 출력, 참A, 행A, 참B, 결과, r):
    """A3-2 (가) · (다) 한 요청의 생성 판(타일 판 + 접기 — 칸 판 포함)을 프롬프트 길의 같은 행(fp32 · bf16)과 CPU 참조(있는 행)와,
    (나) 표 스텝(행 64 — 연속 행 · 앞쪽 그룹이 있는 행 · 없는 행, 타일 판 넷표 · 넷표4 × 격자, 접기 넓표 · 표)을 프롬프트 길의 bf16 과."""
    차 = {"짧은 대 프롬프트": 0, "짧은 대 CPU": 0, "bf16 대 프롬프트": 0, "칸 판 bf16 대 프롬프트": 0}
    경우들 = [(1, 60, 4, "넷"), (1, 1020, 4, "넷"), (1, 1020, 16, ""), (1, 0, 1, "넷"), (1, 63, 2, "넷"), (1, 1087, 13, ""),
            (0, 8211, 1, "넷"), (0, 5121, 1, "넷"), (0, 7700, 2, "넷"), (0, 2048, 4, "넷"), (0, 4097, 16, "")]
    칸수, cpu칸 = 0, 0
    for 슬롯, p0, n, 넷 in 경우들:
        dr.올리기(칸.q, np.ascontiguousarray(CPU[슬롯][0][p0:p0 + n].reshape(n, AW)))
        dr.올리기(칸.걸음, np.array([p0], np.int64))
        기대 = 출력[슬롯][p0:p0 + n]
        조각 = "정수조각어텐션넷" if 넷 else "정수조각어텐션"
        조각띄움(판_, 칸, 조각, n, p0, 슬롯)
        접기띄움(판_, 칸, "정수조각접기짧은", n, p0)
        dr.맞추기()
        o = dr.내리기(칸.out, np.zeros(n * AW, f32)).reshape(n, AW)
        차["짧은 대 프롬프트"] += 비트차(o, 기대)
        칸수 += n * AW
        참 = None
        if 슬롯 == 1 and p0 + n <= 1100:
            참 = 참B[p0:p0 + n]
        elif 슬롯 == 0 and all(p in 행A for p in range(p0, p0 + n)):
            참 = 참A[[행A.index(p) for p in range(p0, p0 + n)]]
        if 참 is not None:
            차["짧은 대 CPU"] += 비트차(o, 참)
            cpu칸 += n * AW
        bf기대 = C.BF16로(기대)
        for 접기 in ("정수조각접기", "정수조각접기넓"):
            접기띄움(판_, 칸, 접기, n, p0)
            dr.맞추기()
            차["bf16 대 프롬프트"] += int(np.count_nonzero(dr.내리기(칸.bf, np.zeros(n * AW, np.uint16)).reshape(n, AW) != bf기대))
        조각띄움(판_, 칸, 조각 + "칸", n, p0, 슬롯, 걸음=True)
        for 접기 in ("정수조각접기칸", "정수조각접기넓칸"):
            접기띄움(판_, 칸, 접기, n, p0, 걸음=True)
            dr.맞추기()
            차["칸 판 bf16 대 프롬프트"] += int(np.count_nonzero(dr.내리기(칸.bf, np.zeros(n * AW, np.uint16)).reshape(n, AW) != bf기대))
    결과["생성 가 · 다 — 한 요청(타일 판 + 접기) 대 프롬프트 길 · CPU"] = dict(차, **{"경우": len(경우들), "짧은 칸": 칸수, "CPU 와 견준 칸": cpu칸})
    print(f"생성 가 · 다: {차} · 칸 {칸수} · CPU 칸 {cpu칸}", flush=True)
    행들 = ([(0, 8000 + i) for i in range(4)] + [(0, 5000 + i) for i in range(8)] + [(1, 1024 + i) for i in range(3)] +
          [(1, p) for p in (0, 63, 64, 100, 1023, 1099)] + [(0, p) for p in (2047, 2048, 4095, 4096, 6000, 7700, 8211)])
    while len(행들) < 64:
        s = int(r.integers(0, 2))
        행들.append((s, int(r.integers(0, 1100 if s == 1 else 글길이))))
    B = len(행들)
    슬롯들 = np.array([s for s, _ in 행들], np.int64)
    위치들 = np.array([p for _, p in 행들], np.int64)
    dr.올리기(칸.q, np.stack([CPU[s][0][p].reshape(AW) for s, p in 행들]))
    기대 = C.BF16로(np.stack([출력[s][p] for s, p in 행들]))
    dr.올리기(칸.위치표, 위치들)
    dr.올리기(칸.슬롯표, 슬롯들)
    표차 = {}
    for 한 in (1024, 1 << 40):
        dr.올리기(칸.먼표, 먼표만들기(위치들, 슬롯들, 한))
        for 묶이름 in ("정수조각어텐션묶음표", "정수조각어텐션넷묶음표"):
            판_.띄우기(묶이름, ((최대길이 + 1023) // 1024, KVH * B), 128,
                     [(1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.묶음칸), (0, B), (0, 1), (1, 칸.위치표), (1, 칸.슬롯표), (0, 최대길이), (1, 칸.먼표)])
        for 조각, 격 in (("정수조각어텐션넷표", 4), ("정수조각어텐션넷표4", 8), ("정수조각어텐션넷표", 조각수)):
            판_.띄우기(조각, (격, KVH * B), 128,
                     [(1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.조각칸), (0, B), (0, 1), (1, 칸.위치표), (1, 칸.슬롯표), (0, 최대길이), (1, 칸.먼표)])
            for 접기, T in (("정수조각접기넓표", 1024), ("정수조각접기표", 128)):
                판_.띄우기(접기, (H, B), T, [(1, 칸.조각칸), (1, 칸.qi), (1, 칸.bf), (0, B), (0, 1), (1, 칸.위치표), (0, 최대길이), (1, 칸.묶음칸),
                                          (1, 칸.먼표)])
                dr.맞추기()
                표차[f"앞쪽 그룹 {'있음' if 한 == 1024 else '없음'} · {조각} 격자 {격} · {접기}"] = int(np.count_nonzero(
                    dr.내리기(칸.bf, np.zeros(B * AW, np.uint16)).reshape(B, AW) != 기대))
    결과["생성 나 — 표 스텝(행 64) bf16 대 프롬프트 길"] = {"행": B, "앞쪽 그룹이 있는 행": int(np.count_nonzero(먼표만들기(위치들, 슬롯들)[:B])),
                                              "다른 칸": 표차}
    print(f"생성 나: 다른 칸 합 {sum(표차.values())} (경우 {len(표차)})", flush=True)
    return all(v == 0 for v in 차.values()) and all(v == 0 for v in 표차.values())


def 생성속도(dr, ptx, 이름, 결과):
    """A3-2 속도: 표 스텝 어텐션(앞쪽 그룹 + 타일 + 접기 — 엔진의 고름을 따라) — 행 1 · 8 · 64(행마다 슬롯 하나) × 깊이 640 · 2,048 · 8,192,
    층 하나의 µs(데우기 하나 뒤 다섯 번의 중앙값)."""
    판_ = 판(dr, ptx)
    cu = dr.cu
    r = np.random.default_rng(2312)
    kc, vc = dr.할당(64 * 슬롯바이트), dr.할당(64 * 슬롯바이트)
    ke, ve = dr.할당(64 * KVH * 최대길이 * 4), dr.할당(64 * KVH * 최대길이 * 4)
    q, qi = dr.할당(64 * AW * 2), dr.할당(((AW // 32) * 2 + 8) * 64 * 4)
    조각칸, 묶음칸, bf = dr.할당(64 * H * 조각수 * SH * 4), dr.할당(64 * H * ((최대길이 + 1023) // 1024) * SH * 4), dr.할당(64 * AW * 2)
    위치표, 슬롯표, 먼표 = dr.할당(64 * 8), dr.할당(64 * 8), dr.할당(128 * 8)
    if 이름 != "정수":
        한슬롯 = C.F16로(r.standard_normal(슬롯바이트 // 2).astype(f32))
        dr.올리기(q, C.F16로(r.standard_normal(64 * AW).astype(f32)))
    else:
        한슬롯 = r.integers(-60, 60, 슬롯바이트, dtype=np.int8)
        dr.올리기(q, r.integers(-60, 60, 64 * AW * 2, dtype=np.int8))
        dr.올리기(qi, np.full(((AW // 32) * 2 + 8) * 64, (130 << 23) + 4194304, np.int32))
        지수 = np.full(KVH * 최대길이 * 4, 110, np.uint8)
        for s in range(64):
            dr.올리기(ke + s * 지수.nbytes, 지수)
            dr.올리기(ve + s * 지수.nbytes, 지수)
    for s in range(64):
        dr.올리기(kc + s * 슬롯바이트, 한슬롯)
        dr.올리기(vc + s * 슬롯바이트, 한슬롯)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
    dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))
    kv = [(1, kc), (1, vc), (1, ke), (1, ve)]
    표 = {}
    for B in (1, 8, 64):
        for 깊이 in (640, 2048, 8192):
            위치들 = np.full(B, 깊이 - 1, np.int64)
            슬롯들 = np.arange(B, dtype=np.int64)
            먼 = 먼표만들기(위치들, 슬롯들)
            dr.올리기(위치표, 위치들)
            dr.올리기(슬롯표, 슬롯들)
            dr.올리기(먼표, 먼)
            앞 = bool((먼[:B] > 0).any())
            G = (깊이 - 1) // 1024 + 1
            조각 = "정수조각어텐션넷표4" if B >= 2 else "정수조각어텐션넷표"
            격 = min(4 if B >= 64 else (8 if B >= 8 else 128), 조각수)
            좁 = 앞 or B >= G
            시간들 = []
            for k in range(6):
                dr.확인(cu.cuEventRecord(ev0, None))
                if 앞:
                    판_.띄우기("정수조각어텐션넷묶음표", ((최대길이 + 1023) // 1024, KVH * B), 128,
                             [(1, q), (1, qi)] + kv + [(1, 묶음칸), (0, B), (0, 1), (1, 위치표), (1, 슬롯표), (0, 최대길이), (1, 먼표)])
                판_.띄우기(조각, (격, KVH * B), 128, [(1, q), (1, qi)] + kv + [(1, 조각칸), (0, B), (0, 1), (1, 위치표), (1, 슬롯표), (0, 최대길이), (1, 먼표)])
                판_.띄우기("정수조각접기표" if 좁 else "정수조각접기넓표", (H, B), 128 if 좁 else 1024,
                         [(1, 조각칸), (1, qi), (1, bf), (0, B), (0, 1), (1, 위치표), (0, 최대길이), (1, 묶음칸), (1, 먼표)])
                dr.확인(cu.cuEventRecord(ev1, None))
                dr.확인(cu.cuEventSynchronize(ev1))
                ms = ctypes.c_float()
                dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                if k:
                    시간들.append(ms.value)
            표[f"행 {B} · 깊이 {깊이}"] = round(float(np.median(시간들)) * 1000, 1)
    결과[f"생성 속도 {이름} — 층 하나 µs"] = 표
    print(f"생성 속도 {이름}: {표}", flush=True)
    dr.놓기()
    return 표


def 속도(dr, ptx, 이름, 결과):
    """글 A 의 KV(무작위 바이트 — 정수 모듈도 같은 칸 크기)로 청크 16 개의 어텐션 + 접기(bf16 출력) 시간."""
    판_ = 판(dr, ptx)
    cu = dr.cu
    칸 = 칸들(dr, 512)
    r = np.random.default_rng(2311)
    if 이름 != "정수":                      # F16 모듈과 그 진단 변형 — F16 의 KV · q
        kv = C.F16로((r.standard_normal(2 * KVH * 2 * 최대길이 * 64)).astype(f32))
        dr.올리기(칸.kc, kv)
        dr.올리기(칸.vc, kv)
        dr.올리기(칸.q, C.F16로(r.standard_normal(512 * AW).astype(f32)))
    else:
        dr.올리기(칸.kc, r.integers(-60, 60, 2 * KVH * 2 * 최대길이 * 128, dtype=np.int8))
        dr.올리기(칸.vc, r.integers(-60, 60, 2 * KVH * 2 * 최대길이 * 128, dtype=np.int8))
        dr.올리기(칸.ke, np.full(2 * KVH * 최대길이 * 4, 110, np.uint8))
        dr.올리기(칸.ve, np.full(2 * KVH * 최대길이 * 4, 110, np.uint8))
        dr.올리기(칸.q, r.integers(-60, 60, 512 * AW * 2, dtype=np.int8))
        dr.올리기(칸.qi, np.full(((AW // 32) * 2 + 8) * 512, (130 << 23) + 4194304, np.int32))
    ev = [ctypes.c_void_p() for _ in range(3)]
    for e in ev:
        dr.확인(cu.cuEventCreate(ctypes.byref(e), 0))

    def 사이(a, b):
        ms = ctypes.c_float()
        dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev[a], ev[b]))
        return ms.value
    청크, 묶음만, 접기만 = [], [], []
    for c in range(16):
        시작 = 512 * c
        시간들 = []
        for k in range(6):
            dr.확인(cu.cuEventRecord(ev[0], None))
            판_.띄우기("정수어텐션묶음", ((512 + 63) // 64 * H * ((시작 + 511) // 1024 + 1), 1), 128,
                    [(1, 칸.q), (1, 칸.qi)] + 칸.kv() + [(1, 칸.묶음칸), (0, 512), (0, 512), (0, 시작), (0, 최대길이)])
            dr.확인(cu.cuEventRecord(ev[1], None))
            판_.띄우기("정수묶음접기", (H, 512), 128, [(1, 칸.묶음칸), (1, 칸.qi), (1, 칸.bf), (0, 512), (0, 512), (0, 시작), (0, 최대길이)])
            dr.확인(cu.cuEventRecord(ev[2], None))
            dr.확인(cu.cuEventSynchronize(ev[2]))
            if k:
                시간들.append((사이(0, 1), 사이(1, 2), 사이(0, 2)))
        a = np.median(np.array(시간들), axis=0)
        묶음만.append(float(a[0]))
        접기만.append(float(a[1]))
        청크.append(float(a[2]))
    합 = sum(청크)
    결과[f"속도 {이름}"] = {"청크마다 ms(위치시작 512c, 행 512)": [round(x, 3) for x in 청크], "층 하나 ms": round(합, 2),
                         "8,192 프롬프트 어텐션 × 36 층 초": round(합 * 36 / 1000, 3),
                         "어텐션 커널만 — 청크마다 ms": [round(x, 3) for x in 묶음만], "접기 커널만 — 청크마다 ms": [round(x, 3) for x in 접기만],
                         "어텐션 커널만 × 36 초": round(sum(묶음만) * 36 / 1000, 3), "접기 커널만 × 36 초": round(sum(접기만) * 36 / 1000, 3)}
    print(f"속도 {이름}: 층 하나 {합:.2f} ms · × 36 = {합 * 36 / 1000:.3f} 초 (어텐션 {sum(묶음만) * 36 / 1000:.3f} · 접기 {sum(접기만) * 36 / 1000:.3f})",
          flush=True)
    dr.놓기()
    return 합 * 36 / 1000


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ptx, 출력 = sys.argv[1], sys.argv[2]
    일꾼 = int(sys.argv[sys.argv.index("--일꾼") + 1]) if "--일꾼" in sys.argv else min(32, os.cpu_count() or 4)
    dr = G.드라이버()
    cu = dr.cu
    d = ctypes.c_int()
    dr.확인(cu.cuCtxGetDevice(ctypes.byref(d)))
    cc = ctypes.c_int()
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(cc), 75, d))
    계열 = sys.argv[sys.argv.index("--계열") + 1] if "--계열" in sys.argv else ("H" if cc.value >= 9 else "A")
    결과 = {"계산 능력 주": cc.value, "계열": 계열}
    print(f"계산 능력 {cc.value}.x · 계열 {계열} · 일꾼 {일꾼}", flush=True)
    같음 = None
    if "--속도만" not in sys.argv:
        같음 = 비트(dr, 판(dr, ptx), 계열, 일꾼, 결과)
    if "--비트만" not in sys.argv:
        초 = 속도(dr, ptx, sys.argv[sys.argv.index("--이름") + 1] if "--이름" in sys.argv else "F16", 결과)
        결과["속도 문턱 0.31 초 이하"] = 초 <= 0.31
        if "--정수" in sys.argv:
            속도(dr, sys.argv[sys.argv.index("--정수") + 1], "정수", 결과)
        for i, x in enumerate(sys.argv):              # A3-1 진단 — --변형 이름=ptx(같은 이름 · 인자의 커널 — 시간만)
            if x == "--변형":
                이름, 길 = sys.argv[i + 1].split("=", 1)
                속도(dr, 길, 이름, 결과)
        if "--프롬프트만" not in sys.argv:            # A3-2 — 표 스텝 어텐션의 시간(정수 모듈이 있으면 견준다)
            f = 생성속도(dr, ptx, "F16", 결과)
            if "--정수" in sys.argv:
                g = 생성속도(dr, sys.argv[sys.argv.index("--정수") + 1], "정수", 결과)
                비 = {k: round(f[k] / g[k], 3) for k in f}
                결과["생성 속도 F16 ÷ 정수"] = 비
                결과["생성 속도 문턱 1.02 이하"] = all(v <= 1.02 for v in 비.values())
                print(f"생성 속도 F16 ÷ 정수: {비}", flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"비트 · 모두 같음: {같음}", flush=True)


if __name__ == "__main__":
    main()
