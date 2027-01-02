#!/usr/bin/env python3
"""GeulPUv2 — 앱이 셈할 수 없는 모델 파일을 까닭과 함께 받지 않는가를 GPU 없이 본다(빠른 점검 4i — 윈도만). 머리만 있는 작은 GGUF
(텐서 없음)를 임시 자료 폴더의 모델 폴더에 두고 앱을 띄워 /api/state 의 models[].shape(ok · reason)를 본다:
  - qwen2 의 RMSNorm eps 가 10⁻⁶ · 10⁻⁵ 이 아니면 그 까닭(#16 — 모듈의 상수와 다른 eps 로 셈하지 않게)
  - eps 10⁻⁶ · 10⁻⁵ · 열쇠 없음은 eps 규칙을 지나 다음 검사(모델 크기)에서 멈춘다
  - qwen2 에 RoPE 늘이기 정보(rope.scaling.type — none 이 아님)가 있으면 그 까닭(#17 — 늘이지 않은 RoPE 로 셈하지 않게)
  - GeulPUv2 1.0.0 1-6a — 질의 폭(머리 × 128)이 너비와 다른 qwen3(0.6B 의 모양)은 모양 규칙을 지나 다음 검사(토크나이저)에서 멈추고,
    key_length 가 없어 머리 크기(너비 / 머리 수)가 128 이 아니면 그 까닭
  - 0.12.0 12-G1b — 채팅 템플릿은 서버의 jinja 해석기가 풀지 못할 때만 그 까닭(풀리거나 없으면 — 기본 ChatML — 다음 검사에서 멈춘다)
  - 0.12.0 12-G2 — 바이트 BPE 의 사전 처리는 llama.cpp 의 표에 있는 바이트 꼴 이름만(qwen35 · gpt-2 는 지나고, gemma4 · kimi-k2 · 모르는 이름은 그 까닭)

  python -I 시험/모델모양.py <GeulPU.exe> <빈 자료 폴더>
  python -I 시험/모델모양.py <GeulPU.exe> <빈 자료 폴더> --엔진 <서버.exe>
2026-10-24 구조 개선 — --엔진: 앱 옆의 bin 폴더에 server-cuda.exe 로 서버를 두고(임시 폴더) 엔진의 모델 확인(서버 --모델확인 — 엔진/모델확인.gl)의
길을 본다: 필수 메타데이터가 빠진 Gemma 2와 모르는 구조는 엔진의 까닭,
/api/state 의 engine.archs 에 엔진의 구조들. 서버가 뜨지 못하는 기기(NVIDIA 드라이버가 없는 CI 등)면 건너뜀(종료 0).

마지막 줄 '모델 모양: 모두 통과 (N 가지)'(종료 0) 또는 '… 틀림 N'(종료 1)."""
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request

EPS_까닭 = "RMSNorm eps가 10⁻⁶ · 10⁻⁵이 아닌 Qwen2 파일은 지원하지 않습니다"
크기_까닭 = "지원하지 않는 모델 크기입니다"
ROPE_까닭 = "RoPE 늘이기(yarn)가 들어간 Qwen2 파일은 지원하지 않습니다"
토큰_까닭 = "지원하지 않는 토크나이저입니다"
머리_까닭 = "지원하지 않는 헤드 크기입니다"
틀_까닭 = "이 파일의 채팅 템플릿(tokenizer.chat_template)을 GeulPU의 jinja 해석기가 아직 풀지 못합니다"
낱말_까닭 = "token_embd.weight 텐서가 없습니다"
앞_까닭 = "지원하지 않는 토크나이저 사전 처리입니다"


def 글(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def 머리(메타):
    """GGUF v3 머리 — 텐서 0 개, 메타는 (열쇠, 값) — 값이 글이면 string(8), 정수면 uint32(4), 실수면 float32(6)."""
    몸 = b"GGUF" + struct.pack("<I", 3) + struct.pack("<q", 0) + struct.pack("<q", len(메타))
    for 열쇠, 값 in 메타:
        if isinstance(값, str):
            몸 += 글(열쇠) + struct.pack("<I", 8) + 글(값)
        elif isinstance(값, int):
            몸 += 글(열쇠) + struct.pack("<I", 4) + struct.pack("<I", 값)
        else:
            몸 += 글(열쇠) + struct.pack("<I", 6) + struct.pack("<f", 값)
    return 몸 + b"\0" * ((-len(몸)) % 32)


def 경우들():
    구조 = ("general.architecture", "qwen2")
    eps = "qwen2.attention.layer_norm_rms_epsilon"
    return [
        ("eps 10⁻⁴ 은 받지 않는다", [구조, (eps, 1e-4)], EPS_까닭),
        ("eps 10⁻⁷ 은 받지 않는다", [구조, (eps, 1e-7)], EPS_까닭),
        ("eps 10⁻⁶ 은 eps 규칙을 지난다", [구조, (eps, 1e-6)], 크기_까닭),
        ("eps 10⁻⁵ 은 eps 규칙을 지난다(qwen2e5 모듈)", [구조, (eps, 1e-5)], 크기_까닭),
        ("eps 열쇠가 없으면 10⁻⁶ 으로 지난다", [구조], 크기_까닭),
        ("RoPE 늘이기 yarn 은 받지 않는다", [구조, (eps, 1e-6), ("qwen2.rope.scaling.type", "yarn")], ROPE_까닭),
        ("RoPE 늘이기 none 은 지난다", [구조, (eps, 1e-6), ("qwen2.rope.scaling.type", "none")], 크기_까닭),
    ] + 질의폭경우들() + 틀경우들() + 사전처리경우들()


def 질의폭경우들():
    """1-6a — qwen3 의 질의 폭(머리 × 128)이 너비와 다른 모양(Qwen3-0.6B: 너비 1024 · 머리 16 · KV 머리 8 · 확장폭 3072)."""
    q3 = [("general.architecture", "qwen3"), ("qwen3.attention.layer_norm_rms_epsilon", 1e-6), ("qwen3.block_count", 28),
          ("qwen3.embedding_length", 1024), ("qwen3.feed_forward_length", 3072)]
    머리 = [("qwen3.attention.head_count", 16), ("qwen3.attention.head_count_kv", 8)]
    길이 = [("qwen3.attention.key_length", 128), ("qwen3.attention.value_length", 128)]
    return [
        ("qwen3 질의 폭 2048 ≠ 너비 1024 는 모양 규칙을 지난다", q3 + 머리 + 길이, 토큰_까닭),
        ("qwen3 key_length 가 없으면 머리 크기 너비 / 머리 = 64 — 받지 않는다", q3 + 머리, 머리_까닭),
        ("qwen3 머리 수가 없으면 모델 크기에서 멈춘다", q3 + 길이, 크기_까닭),
    ]


def 틀경우들():
    """0.12.0 12-G1b — 서버가 GGUF 의 채팅 템플릿을 jinja 해석기로 그대로 실행한다(Qwen2.5-1.5B 의 모양 · 토크나이저 — 텐서는 없다)."""
    q2 = [("general.architecture", "qwen2"), ("qwen2.attention.layer_norm_rms_epsilon", 1e-6), ("qwen2.embedding_length", 1536),
          ("qwen2.feed_forward_length", 8960), ("qwen2.attention.head_count", 12), ("qwen2.attention.head_count_kv", 2),
          ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]
    return [
        ("풀리지 않는 채팅 템플릿(endfor 없음)은 받지 않는다", q2 + [("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}")], 틀_까닭),
        ("풀리는 채팅 템플릿은 템플릿 검사를 지난다", q2 + [("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}")],
         낱말_까닭),
        ("채팅 템플릿이 없으면(기본 ChatML) 템플릿 검사를 지난다", q2, 낱말_까닭),
    ]



def 사전처리경우들():
    """0.12.0 12-G2 — 바이트 BPE 의 사전 처리(tokenizer.ggml.pre)는 llama.cpp 의 표(엔진/사전처리표.gl)로 — Qwen2.5-1.5B 의 모양에 이름만 바꿔."""
    q2 = [("general.architecture", "qwen2"), ("qwen2.attention.layer_norm_rms_epsilon", 1e-6), ("qwen2.embedding_length", 1536),
          ("qwen2.feed_forward_length", 8960), ("qwen2.attention.head_count", 12), ("qwen2.attention.head_count_kv", 2),
          ("tokenizer.ggml.model", "gpt2")]
    return [
        ("사전 처리 qwen35(Qwen3.5)는 지난다", q2 + [("tokenizer.ggml.pre", "qwen35")], 낱말_까닭),
        ("사전 처리 gpt-2 는 지난다(정규식 엔진)", q2 + [("tokenizer.ggml.pre", "gpt-2")], 낱말_까닭),
        ("사전 처리 gemma4(SentencePiece 꼴 BPE)는 받지 않는다", q2 + [("tokenizer.ggml.pre", "gemma4")], 앞_까닭),
        ("사전 처리 kimi-k2(손으로 짠 나누기만)는 받지 않는다", q2 + [("tokenizer.ggml.pre", "kimi-k2")], 앞_까닭),
        ("모르는 사전 처리는 받지 않는다", q2 + [("tokenizer.ggml.pre", "no-such-pre")], 앞_까닭),
    ]

def 머리텐서(메타, 텐서들):
    """GGUF v3 머리 — 메타는 머리() 와 같고, 텐서는 (이름, [차원…], 형식) — 자료 없이(엔진 --모델확인 --머리만 이 보는 꼴)"""
    몸 = b"GGUF" + struct.pack("<I", 3) + struct.pack("<q", len(텐서들)) + struct.pack("<q", len(메타))
    for 열쇠, 값 in 메타:
        if isinstance(값, str):
            몸 += 글(열쇠) + struct.pack("<I", 8) + 글(값)
        elif isinstance(값, tuple):  # GGUF UINT32 배열. 기존 list는 BOOL 배열이다.
            몸 += 글(열쇠) + struct.pack("<IIQ", 9, 4, len(값)) + struct.pack(f"<{len(값)}I", *값)
        elif isinstance(값, list):
            몸 += 글(열쇠) + struct.pack("<IIQ", 9, 7, len(값)) + bytes(값)
        elif isinstance(값, int):
            몸 += 글(열쇠) + struct.pack("<I", 4) + struct.pack("<I", 값)
        else:
            몸 += 글(열쇠) + struct.pack("<I", 6) + struct.pack("<f", 값)
    for 이름, 차원, 형식 in 텐서들:
        몸 += 글(이름) + struct.pack("<I", len(차원)) + struct.pack(f"<{len(차원)}Q", *차원) + struct.pack("<I", 형식) + struct.pack("<Q", 0)
    return 몸 + b"\0" * ((-len(몸)) % 32)


def 엔진경우들():
    낱말 = [("token_embd.weight", [64, 1000], 0)]
    return [
        ("Gemma 2의 층수가 빠진 머리는 엔진이 거부한다", [("general.architecture", "gemma2")], 낱말, "GGUF 메타데이터에 gemma2.block_count 가 없다"),
        ("모르는 구조 이름도 엔진의 까닭", [("general.architecture", "no-such-arch")], 낱말, "no-such-arch 구조는 받지 않는다 — 받는 구조: "),
        ("prism.hadamard(회전으로 접은 가중치)는 구조와 상관없이 받지 않는다", [("general.architecture", "gemma2"), ("prism.hadamard.block_size", 64)],
         낱말, "prism.hadamard.block_size — 가중치를 회전으로 접은 GGUF"),
    ]


def 큐2혼합시험(서버, 자료):
    """Qwen2.5 0.5B — 입력과 출력에 한 Q8_0 표를 쓰는 네 가지 혼합 파일."""
    메타 = [("general.architecture", "qwen2"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]
    메타 += [("qwen2." + k, v) for k, v in {
        "block_count": 2, "context_length": 32768, "embedding_length": 896, "feed_forward_length": 4864,
        "attention.head_count": 14, "attention.head_count_kv": 2, "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.freq_base": 1e6,
    }.items()]
    경로 = os.path.join(자료, "qwen2-mix.gguf")
    경우 = [
        (6, [14, 12], 8, 6, "Kdown"), (6, [13, 14], 8, 8, "Kdown"),
        (2, [3, 2], 8, 2, "Q41down"), (2, [2, 3], 8, 8, "Q41down"),
        (6, [14, 6], 8, 6, None), (6, [14, 12], 8, 7, None), (6, [14, 12], 2, 6, None),
        (2, [3, 12], 8, 2, None), (2, [3, 2], 8, 3, None),
        (7, [14, 13], 8, 7, "Kdown_Q51"), (7, [13, 12], 8, 8, "Kdown_Q51"),
        (7, [14, 3], 8, 7, None), (7, [14, 13], 8, 6, None),
        (20, [13, 12], 8, 20, "Kdown_Q51"), (20, [14, 12], 8, 7, "Kdown_Q51"),
        (20, [12, 11], 8, 20, "Kdown_Q51"), (20, [11, 10], 8, 20, None),
        (20, [21, 21], 8, 20, "Kdown_Q51_IQ3down"), (20, [11, 21], 8, 20, "Kdown_Q51_IQ3down"),
        (20, [21, 22], 8, 20, "Kdown_Q51_IQ3down_IQ2"), (20, [22, 22], 8, 20, "Kdown_Q51_IQ3down_IQ2"),
        (20, [22, 18], 8, 20, None), (6, [22, 21], 8, 6, None),
        (20, [21, 18], 8, 20, None), (6, [21, 21], 8, 6, None), (20, [12, 12], 8, 3, None), (20, [13, 12], 2, 20, None),
    ]
    for 층, down, 표, up, 옵션 in 경우:
        텐서 = [("token_embd.weight", [896, 151936], 표), ("output_norm.weight", [896], 0)]
        for l in range(2):
            for n, d, f in [
                ("attn_norm", [896], 0), ("ffn_norm", [896], 0), ("attn_q", [896, 896], 층),
                ("attn_k", [896, 128], 층), ("attn_v", [896, 128], 8 if l == 0 else 층),
                ("attn_output", [896, 896], 층), ("ffn_gate", [896, 4864], 층),
                ("ffn_up", [896, 4864], up), ("ffn_down", [4864, 896], down[l]),
            ]:
                if 층 == 20 and n in ("attn_v", "attn_output"):
                    f = 7 if l == 0 and n == "attn_v" else 6
                텐서.append((f"blk.{l}.{n}.weight", d, f))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 옵션 else 1):
            raise SystemExit(f"Qwen2 혼합 판정 오류 — {층} {down} {표} {up} — {r.stderr.decode('utf-8', 'replace')}")
        if 옵션:
            m = json.loads(r.stdout)
            if (m["module"] != f"qwen2Q8_896x14x2x4864x151936_h64_{옵션}"
                    or m["gen_opts"] != ["--헤드", "64", "--RoPE", "64"] + ["--" + x for x in 옵션.split("_")]
                    or m["gen"][1] != "Q8_0" or m["quant"] != {2: "Q4_0", 6: "Q5_0", 7: "Q5_1", 20: "IQ4_NL"}[층]
                    or not m["exact_only"] or not m["vulkan_reason"] or m["shared32_ok"] or m["coop_ok"]):
                raise SystemExit(f"Qwen2 혼합 모듈 오류 — {m}")
    print(f"통과  Qwen2 혼합 {len(경우)}가지")
    return len(경우)


def 표준최소시험(서버, 자료):
    """Qwen3 0.6B의 첫 두 층. Q4_1은 down에만 허용하고 출력과 모듈을 구별한다."""
    메타 = [("general.architecture", "qwen3"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]
    메타 += [("qwen3." + k, v) for k, v in {
        "block_count": 2, "context_length": 40960, "embedding_length": 1024, "feed_forward_length": 3072,
        "attention.head_count": 16, "attention.head_count_kv": 8, "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.key_length": 128, "attention.value_length": 128, "rope.freq_base": 1e6,
    }.items()]
    공통 = [("output_norm.weight", [1024], 0)]
    for l in range(2):
        for 이름, 차원 in [
            ("attn_norm", [1024]), ("ffn_norm", [1024]), ("attn_q_norm", [128]), ("attn_k_norm", [128]),
            ("attn_q", [1024, 2048]), ("attn_k", [1024, 1024]), ("attn_v", [1024, 1024]),
            ("attn_output", [2048, 1024]), ("ffn_gate", [1024, 3072]), ("ffn_up", [1024, 3072]),
            ("ffn_down", [3072, 1024]),
        ]:
            공통.append((f"blk.{l}.{이름}.weight", 차원, 2 if len(차원) == 2 else 0))
    # 낱말, 별도 출력, down 두 층, 잘못된 Q4_1 위치, 예상 모듈 꼬리(None이면 거절)
    꼬리 = "_K_Q41down"
    경우 = [
        (2, None, [2, 2], None, ""), (14, None, [3, 2], None, 꼬리), (14, None, [2, 3], None, 꼬리),
        (14, None, [3, 3], None, 꼬리), (2, 14, [3, 2], None, 꼬리), (14, 14, [3, 2], None, 꼬리),
        (8, None, [3, 2], None, None), (14, 8, [3, 2], None, None), (14, None, [3, 7], None, None),
        (14, None, [3, 2], "ffn_up", None), (14, None, [3, 2], "attn_v", None),
    ]
    경로 = os.path.join(자료, "std-q41.gguf")
    for 낱말, 출력, down, 오류, 기대 in 경우:
        변경 = {f"blk.{l}.ffn_down.weight": f for l, f in enumerate(down)}
        if 오류:
            변경[f"blk.1.{오류}.weight"] = 3
        목록 = [(n, d, 변경.get(n, f)) for n, d, f in 공통] + [("token_embd.weight", [1024, 151936], 낱말)]
        if 출력 is not None:
            목록.append(("output.weight", [1024, 151936], 출력))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (1 if 기대 is None else 0):
            raise SystemExit(f"표준 Q4_1 판정 오류 — {낱말} {출력} {down} {오류} — {r.stderr.decode('utf-8', 'replace')}")
        if 기대 is None:
            continue
        m = json.loads(r.stdout)
        if (m["module"] != "qwen3Q4_1024x16x8x3072x151936" + 기대
                or m["gen_opts"] != (["--K낱말", "--Q41down"] if 기대 else [])
                or m["exact_only"] != bool(기대) or bool(m["vulkan_reason"]) != bool(기대)
                or (기대 and (m["shared32_ok"] or m["coop_ok"]))):
            raise SystemExit(f"표준 Q4_1 모듈 오류 — {m}")
    # Q3_K는 표준 층에서 Q6_K 판으로 펼친다. 낱말표와 출력까지 허용하지 않는다.
    혼합 = [(14, 11, None, True), (11, 11, None, False), (14, 12, None, False), (14, 11, 11, False)]
    for 낱말, up, 출력, 허용 in 혼합:
        목록 = [("token_embd.weight", [1024, 151936], 낱말)]
        for n, d, t in 공통:
            if t == 2:
                t = 11 if n.split(".")[2] in ("attn_q", "attn_k", "ffn_gate", "ffn_up") else 12
                if n == "blk.1.ffn_up.weight":
                    t = up
            목록.append((n, d, t))
        if 출력 is not None:
            목록.append(("output.weight", [1024, 151936], 출력))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"표준 Q3_K 판정 오류 — {낱말} {up} {출력} — {r.stderr.decode('utf-8', 'replace')}")
        if 허용 and json.loads(r.stdout)["module"] != "qwen3K_1024x16x8x3072x151936":
            raise SystemExit("표준 Q3_K는 기존 K 모듈을 써야 한다")
    # 실제 Q2_K와 Q3_K가 섞인 경우. 첫 q만 보지 않고 뒤쪽의 구간도 확인한다.
    둘 = [
        ({}, True), ({"blk.0.attn_q.weight": 11}, True), ({"blk.1.attn_v.weight": 10}, True),
        ({"token_embd.weight": 10}, False), ({"output.weight": 10}, False),
        ({"token_embd.weight": 10, "output.weight": 14}, True),
        ({"token_embd.weight": 10, "output.weight": 11}, False),
        ({"token_embd.weight": 10, "output.weight": 10}, False),
        ({"token_embd.weight": 10, "output.weight": 14, "blk.0.attn_v.weight": 1}, False),
        ({"blk.1.attn_output.weight": 10}, False), ({"blk.1.ffn_down.weight": 10}, False),
        ({"blk.1.ffn_up.weight": 11}, False), ({"blk.0.attn_v.weight": 1}, False),
        ({"blk.0.attn_v.weight": 23}, True),
        ({"blk.0.attn_v.weight": 23, "token_embd.weight": 10, "output.weight": 14}, False),
    ]
    for 변경, 허용 in 둘:
        목록 = [("token_embd.weight", [1024, 151936], 변경.get("token_embd.weight", 14))]
        for n, d, t in 공통:
            if t == 2:
                t = 10 if n.split(".")[2] in ("attn_q", "attn_k", "ffn_gate", "ffn_up") else 11
            목록.append((n, d, 변경.get(n, t)))
        if "output.weight" in 변경:
            목록.append(("output.weight", [1024, 151936], 변경["output.weight"]))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"Q2_K 판정 오류 — {변경} — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            낱말2 = 변경.get("token_embd.weight") == 10
            앞 = "qwen3KI" if 23 in 변경.values() else "qwen3K"
            모듈 = 앞 + "_1024x16x8x3072x151936_Q2K" + ("_Q2E" if 낱말2 else "")
            if (m["module"] != 모듈 or m["gen_opts"] != (["--Q2K", "--Q2K낱말"] if 낱말2 else ["--Q2K"])
                    or m["quant"] != "Q2_K" or not m["exact_only"] or not m["vulkan_reason"]
                    or any(m[k] for k in ("kv8_ok", "fast_attention_ok", "shared32_ok", "coop_ok"))):
                raise SystemExit(f"Q2_K 모듈 오류 — {m}")
    # Q6_K 공유 표와 IQ4_NL 일곱 투영. Llama처럼 v만 Q5_K인 경우도 있다.
    넷 = [
        ({}, True), ({"blk.0.attn_v.weight": 13}, True),
        ({"blk.0.attn_q.weight": 12}, True), ({"blk.1.ffn_gate.weight": 13}, False),
        ({"token_embd.weight": 20}, False), ({"output.weight": 20}, False),
        ({"token_embd.weight": 20, "output.weight": 14}, True),
        ({"token_embd.weight": 20, "output.weight": 14, "blk.1.ffn_down.weight": 1}, False),
        ({"token_embd.weight": 20, "output.weight": 14, "blk.0.attn_k.weight": 19}, False),
        ({"token_embd.weight": 21, "output.weight": 13}, False),
        ({"blk.1.ffn_down.weight": 1}, False),
    ]
    for 변경, 허용 in 넷:
        목록 = [("token_embd.weight", [1024, 151936], 변경.get("token_embd.weight", 14))]
        목록.extend((n, d, 변경.get(n, 20 if t == 2 else t)) for n, d, t in 공통)
        if "output.weight" in 변경:
            목록.append(("output.weight", [1024, 151936], 변경["output.weight"]))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"IQ4_NL 판정 오류 — {변경} — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            낱말4 = 변경.get("token_embd.weight") == 20
            모듈 = "qwen3K_1024x16x8x3072x151936_IQ4NL" + ("_IQ4E" if 낱말4 else "")
            옵션 = ["--IQ4NL", "--IQ4NL낱말"] if 낱말4 else ["--IQ4NL"]
            if (m["module"] != 모듈 or m["gen_opts"] != 옵션
                    or m["quant"] != "IQ4_NL" or not m["exact_only"] or not m["vulkan_reason"]
                    or any(m[k] for k in ("kv8_ok", "fast_attention_ok", "shared32_ok", "coop_ok"))):
                raise SystemExit(f"IQ4_NL 모듈 오류 — {m}")
    # IQ3_M에는 IQ3_S인 층과 Q4_K인 층이 섞인다. 첫 층만으로 판정하지 않는다.
    셋 = [
        ({}, True), ({"token_embd.weight": 21, "output.weight": 14}, True),
        ({"blk.0.attn_q.weight": 12, "blk.1.attn_v.weight": 21}, True),
        ({"token_embd.weight": 21}, False), ({"output.weight": 21}, False),
        ({"blk.1.attn_output.weight": 21}, True), ({"blk.1.ffn_up.weight": 12}, False),
        ({"blk.0.attn_q.weight": 10}, True), ({"blk.1.attn_k.weight": 10}, True),
        ({"token_embd.weight": 10, "output.weight": 14}, False),
        ({"blk.0.attn_v.weight": 23}, True), ({"blk.1.ffn_down.weight": 1}, False),
        ({"blk.1.attn_q.weight": 18}, True), ({"blk.1.attn_output.weight": 18}, False),
        ({"blk.1.ffn_gate.weight": 18, "blk.1.ffn_up.weight": 18}, True),
        ({"blk.1.ffn_gate.weight": 18}, False), ({"blk.0.attn_k.weight": 18, "blk.1.attn_q.weight": 10}, True),
        ({"blk.1.attn_q.weight": 18, "token_embd.weight": 21, "output.weight": 14}, True),
        ({"blk.0.attn_q.weight": 18, "token_embd.weight": 18, "output.weight": 14}, False),
    ]
    # IQ3_XXS 파일에는 IQ2_S q · k가 들어간다. IQ2_M은 gate · up과 down에도 쓴다.
    셋.extend([
        ({"blk.0.attn_q.weight": 22, "blk.0.attn_k.weight": 22, "blk.0.attn_v.weight": 18,
          "token_embd.weight": 21, "output.weight": 13}, True),
        ({"blk.1.ffn_gate.weight": 22, "blk.1.ffn_up.weight": 22, "blk.1.ffn_down.weight": 22,
          "token_embd.weight": 13}, True),
        ({"blk.0.attn_k.weight": 17, "blk.1.attn_q.weight": 22}, True),
        ({"blk.0.attn_v.weight": 22}, True),
        ({"blk.1.ffn_gate.weight": 22}, False), ({"blk.0.attn_output.weight": 17}, False),
        ({"blk.0.attn_output.weight": 22}, False), ({"token_embd.weight": 22, "output.weight": 13}, False),
        ({"output.weight": 17}, False), ({"blk.0.attn_q.weight": 22, "blk.1.ffn_down.weight": 1}, False),
        ({"blk.0.attn_q.weight": 22, "blk.1.attn_v.weight": 10}, True),
        ({"blk.0.attn_q.weight": 22, "blk.1.attn_v.weight": 23}, True),
        ({"blk.0.attn_q.weight": 16, "blk.0.attn_output.weight": 16, "blk.1.ffn_down.weight": 22}, True),
        ({"blk.0.attn_q.weight": 16, "blk.0.attn_v.weight": 18, "blk.0.ffn_down.weight": 16}, True),
        ({"blk.0.attn_q.weight": 22, "blk.1.ffn_gate.weight": 16, "blk.1.ffn_up.weight": 16}, True),
        ({"blk.1.attn_output.weight": 16}, True),
        ({"blk.1.ffn_up.weight": 16}, False), ({"token_embd.weight": 16}, False),
        ({"output.weight": 16}, False), ({"blk.0.attn_q.weight": 16, "blk.0.attn_v.weight": 1}, False),
        ({"blk.0.attn_q.weight": 16, "token_embd.weight": 10, "output.weight": 13}, False),
        ({"blk.0.attn_q.weight": 19}, True), ({"blk.0.attn_q.weight": 39}, False),
        ({"blk.0.attn_q.weight": 10, "token_embd.weight": 21, "output.weight": 13}, False),
        ({"blk.1.attn_k.weight": 23, "token_embd.weight": 21, "output.weight": 13}, False),
        # IQ1_S와 IQ1_M이 한 파일에서 섞이며 o는 IQ2_XXS, v는 Q2_K일 수 있다.
        ({"blk.0.attn_q.weight": 19, "blk.0.attn_k.weight": 29, "blk.1.attn_output.weight": 16,
          "blk.1.ffn_gate.weight": 19, "blk.1.ffn_up.weight": 19, "blk.0.ffn_down.weight": 29,
          "blk.0.attn_v.weight": 10}, True),
        ({"blk.0.attn_q.weight": 29, "blk.0.attn_v.weight": 18, "blk.1.ffn_down.weight": 19}, True),
        ({"blk.1.ffn_gate.weight": 29, "blk.1.ffn_up.weight": 19}, False),
        ({"token_embd.weight": 19, "output.weight": 13}, False), ({"output.weight": 29}, False),
        ({"blk.0.attn_q.weight": 19, "blk.0.attn_v.weight": 1}, False),
        ({"blk.1.attn_k.weight": 29, "token_embd.weight": 21, "output.weight": 13}, False),
        # UD-Q2_K_XL, UD-IQ3_XXS, UD-Q3_K_XL과 같은 형식 조합
        ({"blk.0.attn_q.weight": 18, "blk.0.attn_k.weight": 18, "blk.0.ffn_down.weight": 23,
          "blk.1.attn_k.weight": 17, "blk.1.attn_q.weight": 17, "blk.1.ffn_gate.weight": 22,
          "blk.1.ffn_up.weight": 22, "blk.1.attn_v.weight": 10}, True),
        ({"blk.0.attn_q.weight": 17, "blk.0.attn_v.weight": 18, "blk.1.ffn_down.weight": 23}, True),
        ({"blk.0.attn_q.weight": 18, "blk.1.ffn_down.weight": 23, "blk.1.attn_v.weight": 11}, True),
    ])
    for 변경, 허용 in 셋:
        목록 = [("token_embd.weight", [1024, 151936], 변경.get("token_embd.weight", 14))]
        for n, d, t in 공통:
            if t == 2:
                t = 12 if n.split(".")[2] in ("attn_v", "attn_output") or n == "blk.0.ffn_down.weight" else 21
            목록.append((n, d, 변경.get(n, t)))
        if "output.weight" in 변경:
            목록.append(("output.weight", [1024, 151936], 변경["output.weight"]))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"IQ1 · IQ2 · IQ3 판정 오류 — {변경} — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            낱말3 = 변경.get("token_embd.weight") == 21
            앞 = "qwen3KI" if 23 in 변경.values() else "qwen3K"
            모듈 = 앞 + "_1024x16x8x3072x151936_IQ3S" + ("_IQ3E" if 낱말3 else "")
            옵션 = ["--IQ3S", "--IQ3S낱말"] if 낱말3 else ["--IQ3S"]
            초소 = 18 in 변경.values()
            if 초소:
                옵션.append("--IQ3X")
                모듈 += "_IQ3X"
            형식 = "IQ3_XXS" if 초소 else "IQ3_S"
            if any(f in 변경.values() for f in (16, 17, 22)):
                옵션.append("--IQ2")
                모듈 += "_IQ2"
                형식 = next({16: "IQ2_XXS", 17: "IQ2_XS", 22: "IQ2_S"}[t] for _, _, t in 목록 if t in (16, 17, 22))
            if 16 in 변경.values():
                옵션.append("--IQ2XX")
                모듈 += "_IQ2XX"
            한비트 = next((t for _, _, t in 목록 if t in (19, 29)), None)
            if 한비트:
                옵션.append("--IQ1")
                모듈 += "_IQ1"
            if 10 in 변경.values():
                옵션.append("--Q2K")
                모듈 += "_Q2K"
                형식 = "Q2_K"
            if 한비트:
                형식 = "IQ1_S" if 한비트 == 19 else "IQ1_M"
            if (m["module"] != 모듈 or m["gen_opts"] != 옵션
                    or m["quant"] != 형식 or not m["exact_only"] or not m["vulkan_reason"]
                    or any(m[k] for k in ("kv8_ok", "fast_attention_ok", "shared32_ok", "coop_ok"))):
                raise SystemExit(f"IQ1 · IQ2 · IQ3 모듈 오류 — {m}")
    print(f"통과  표준 Q4_1 down {len(경우)}가지 · Q3_K {len(혼합)}가지 · Q2_K {len(둘)}가지 · IQ1 · IQ2 · IQ3 {len(셋)}가지 · IQ4_NL {len(넷)}가지")
    return len(경우) + len(혼합) + len(둘) + len(셋) + len(넷)


def 큐3전문가시험(서버, 자료):
    """30B-A3B와 Coder는 일반 FFN 폭과 문맥 길이가 다르지만 전문가 모듈은 같다."""
    표 = {"block_count": 2, "context_length": 40960, "embedding_length": 2048, "feed_forward_length": 6144,
         "attention.head_count": 32, "attention.head_count_kv": 4, "attention.layer_norm_rms_epsilon": 1e-6,
         "attention.key_length": 128, "attention.value_length": 128, "rope.freq_base": 1e6,
         "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 768}
    공통 = [("token_embd.weight", [2048, 151936], 12), ("output.weight", [2048, 151936], 14),
          ("output_norm.weight", [2048], 0)]
    for l in range(2):
        층 = [("attn_norm", [2048], 0), ("ffn_norm", [2048], 0), ("attn_q_norm", [128], 0), ("attn_k_norm", [128], 0),
             ("attn_q", [2048, 4096], 12), ("attn_k", [2048, 512], 12), ("attn_v", [2048, 512], 14),
             ("attn_output", [4096, 2048], 12), ("ffn_gate_inp", [2048, 128], 0),
             ("ffn_gate_exps", [2048, 768, 128], 12), ("ffn_up_exps", [2048, 768, 128], 12),
             ("ffn_down_exps", [768, 2048, 128], 14 if l == 0 else 12)]
        공통.extend((f"blk.{l}.{n}.weight", dims, t) for n, dims, t in 층)
    경우 = [
        ({}, {}, True),
        ({"context_length": 262144, "feed_forward_length": 5472, "rope.freq_base": 1e7,
          "expert_shared_feed_forward_length": 0}, {}, True),
        ({"expert_count": 127}, {}, False), ({"expert_used_count": 0}, {}, False),
        ({"expert_feed_forward_length": 512}, {}, False), ({"expert_shared_feed_forward_length": 768}, {}, False),
        ({"attention.key_length": 64}, {}, False), ({"rope.scaling.type": "yarn"}, {}, False),
        ({}, {"blk.1.ffn_up_exps.weight": 13}, False), ({}, {"blk.1.ffn_gate_inp.weight": 1}, False),
        ({}, {"blk.1.ffn_down_exps.weight": 8}, False), ({}, {"blk.1.attn_q.weight": 2}, False),
    ]
    def 머리정보(변경):
        항목 = [("general.architecture", "qwen3moe"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]
        return 항목 + [("qwen3moe." + k, v) for k, v in {**표, **변경}.items()]

    for i, (변경, 형식, 허용) in enumerate(경우):
        메타 = 머리정보(변경)
        텐서 = [(n, dims, 형식.get(n, t)) for n, dims, t in 공통]
        경로 = os.path.join(자료, "qwen3moe.gguf")
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"qwen3moe 머리 {i} 판정 오류 — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            o = json.loads(r.stdout)
            if (o["module"] != "qwen3moeKW16_2048x32x4x768x151936_MoEK" or o["gen"][0] != "qwen3큰"
                    or o["gen_opts"] != ["--W16", "--MoE", "K"] or not o["exact_only"] or not o["vulkan_reason"]
                    or (o["experts"], o["experts_used"], o["ffn"]) != (128, 8, 768)):
                raise SystemExit(f"qwen3moe 생성 정보 오류 — {o}")
    메타 = 머리정보({})
    q8 = [(n, dims, 8 if t in (12, 14) else t) for n, dims, t in 공통]
    for 혼합 in (None, "blk.1.attn_v.weight", "blk.0.ffn_gate_exps.weight", "output.weight"):
        텐서 = [(n, dims, 12 if n == 혼합 else t) for n, dims, t in q8]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (1 if 혼합 else 0):
            raise SystemExit(f"qwen3moe Q8_0 판정 오류 — {혼합} — {r.stderr.decode('utf-8', 'replace')}")
        if not 혼합:
            o = json.loads(r.stdout)
            if o["module"] != "qwen3moeQ8_2048x32x4x768x151936_MoEQ8" or o["gen_opts"] != ["--MoE", "Q8_0", "--W16"]:
                raise SystemExit(f"qwen3moe Q8_0 모듈 오류 — {o}")
    # IQ4_XS가 일반 행렬에만 있으면 전문가 판은 K 그대로다.
    아이큐 = [
        ({n: 23 for n, _, _ in 공통 if "_exps." in n}, "KI"),
        ({"blk.1.ffn_down_exps.weight": 23}, "KI"),
        ({"blk.0.ffn_gate_exps.weight": 23, "blk.0.ffn_up_exps.weight": 23}, "KI"),
        ({"blk.1.attn_q.weight": 23}, "K"),
        ({"blk.0.ffn_gate_exps.weight": 23}, None),
        ({"blk.1.ffn_down_exps.weight": 23, "blk.0.ffn_down_exps.weight": 8}, None),
    ]
    for 형식, 전문가 in 아이큐:
        텐서 = [(n, dims, 형식.get(n, t)) for n, dims, t in 공통]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 전문가 else 1):
            raise SystemExit(f"qwen3moe IQ4_XS 판정 오류 — {형식} — {r.stderr.decode('utf-8', 'replace')}")
        if 전문가:
            o = json.loads(r.stdout)
            if (o["module"] != f"qwen3moeKIW16_2048x32x4x768x151936_MoE{전문가}"
                    or o["gen"][:2] != ["qwen3큰", "KI"] or o["gen_opts"] != ["--W16", "--MoE", 전문가]
                    or not o["exact_only"] or not o["vulkan_reason"]):
                raise SystemExit(f"qwen3moe IQ4_XS 모듈 오류 — {o}")
    수 = len(경우) + 4 + len(아이큐)
    print(f"통과  qwen3moe 모양과 형식 {수}가지")
    return 수


def 엑사큰시험(서버, 자료):
    """32B의 LLLG, 출력 분리와 4,096 문맥 한도를 검사한다."""
    경로 = os.path.join(자료, "exaone4-32.gguf")
    패턴 = [1, 1, 1, 0] * 16
    메타 = {"general.architecture": "exaone4", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "exaone4"}
    메타.update({"exaone4." + k: v for k, v in {
        "block_count": 64, "embedding_length": 5120, "feed_forward_length": 27392, "vocab_size": 102400,
        "attention.head_count": 40, "attention.head_count_kv": 8, "attention.key_length": 128,
        "attention.value_length": 128, "attention.layer_norm_rms_epsilon": 1e-5,
        "context_length": 131072, "rope.freq_base": 1e6, "attention.sliding_window": 4096,
        "attention.sliding_window_pattern": 패턴,
    }.items()})
    수 = 0
    for 표, 판 in ((8, "Q8"), (12, "K"), (13, "K"), (14, "K"), (23, "KI")):
        텐서 = {"token_embd.weight": ([5120, 102400], 표), "output_norm.weight": ([5120], 0),
              "rope_freqs.weight": ([64], 0), "output.weight": ([5120, 102400], 8 if 표 == 8 else 14)}
        for i in range(64):
            p = f"blk.{i}."
            for k, n in (("post_attention_norm", 5120), ("post_ffw_norm", 5120), ("attn_q_norm", 128), ("attn_k_norm", 128)):
                텐서[p + k + ".weight"] = ([n], 0)
            for k, n in (("attn_q", 5120), ("attn_k", 1024), ("attn_output", 5120), ("ffn_gate", 27392), ("ffn_up", 27392)):
                텐서[p + k + ".weight"] = ([5120, n], 표)
            값 = 13 if 표 == 23 else 14 if 표 in (12, 13) and i % 2 else 표
            텐서[p + "attn_v.weight"] = ([5120, 1024], 값)
            텐서[p + "ffn_down.weight"] = ([27392, 5120], 값 if i % 2 else 표)
        경우 = [({}, {}, True)]
        for k, v in (("output.weight", ([5120, 102400], 12)), ("blk.63.attn_output.weight", ([5120, 5120], 1)),
                     ("blk.63.attn_v.weight", ([5120, 1024], 23)), ("blk.63.ffn_down.weight", ([27392, 5120], 10))):
            경우.append(({}, {k: v}, False))
        if 표 == 12:
            경우.extend(({"exaone4." + k: v}, {}, False) for k, v in (
                ("attention.sliding_window_pattern", 패턴[:-1]), ("attention.sliding_window_pattern", 패턴[:-1] + [1]),
                ("attention.sliding_window_pattern", 패턴[:-1] + [2]), ("attention.sliding_window_pattern", 1),
                ("attention.sliding_window", 4095), ("nextn_predict_layers", 1), ("rope.freq_base_swa", 10000.),
                ("context_length", 262144), ("attention.key_length", 64), ("vocab_size", 153600)))
        for 변경, 대체, 정상 in 경우:
            with open(경로, "wb") as f:
                f.write(머리텐서(list((메타 | 변경).items()), [(k, *v) for k, v in (텐서 | 대체).items()]))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            if r.returncode != (0 if 정상 else 1):
                raise SystemExit(f"exaone4-32B {표} {변경} {대체} — {r.stderr.decode('utf-8', 'replace')}")
            if 정상:
                m = json.loads(r.stdout)
                if (m["module"] != f"qwen2e5{판}_5120x40x8x27392x102400_EXAONE4" or m["tokenizer_reason"] or
                        m["context"] != 131072 or m["gen_opts"] != ["--EXAONE4"] or not m["exact_only"]):
                    raise SystemExit(f"exaone4-32B 모듈 또는 한도 오류 — {m}")
            수 += 1
    return 수


def 엑사시험(서버, 자료):
    """EXAONE 4.0 1.2B는 전역 어텐션, 후정규화 두 개와 공유 출력이 필요하다."""
    경로 = os.path.join(자료, "exaone4.gguf")
    메타 = {"general.architecture": "exaone4", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "exaone4"}
    메타.update({"exaone4." + k: 값 for k, 값 in {
        "block_count": 1, "embedding_length": 2048, "feed_forward_length": 4096, "context_length": 65536,
        "attention.head_count": 32, "attention.head_count_kv": 8, "vocab_size": 102400,
        "attention.key_length": 64, "attention.value_length": 64, "rope.freq_base": 1e6,
        "attention.layer_norm_rms_epsilon": 1e-5,
    }.items()})
    텐서 = {"token_embd.weight": ([2048, 102400], 8), "output_norm.weight": ([2048], 0),
          "rope_freqs.weight": ([32], 0), "blk.0.ffn_down.weight": ([4096, 2048], 8)}
    for k, n in (("post_attention_norm", 2048), ("post_ffw_norm", 2048), ("attn_q_norm", 64), ("attn_k_norm", 64)):
        텐서["blk.0." + k + ".weight"] = ([n], 0)
    for k, n in (("attn_q", 2048), ("attn_k", 512), ("attn_v", 512), ("attn_output", 2048),
                 ("ffn_gate", 4096), ("ffn_up", 4096)):
        텐서["blk.0." + k + ".weight"] = ([2048, n], 8)
    실수표 = {k: (모양, 30) for k, (모양, t) in 텐서.items() if t == 8}
    경우 = [({}, {}, "Q8"), ({}, 실수표, "W16")]
    for t in (1, 0, 8, 12):
        경우.append(({}, 실수표 | {"blk.0.ffn_up.weight": ([2048, 4096], t)}, None))
    for a, b, 판 in ((12, 14, "K"), (13, 14, "K"), (14, 14, "K"), (23, 13, "KI")):
        혼합 = {k: (모양, a) for k, (모양, t) in 텐서.items() if t == 8}
        혼합["token_embd.weight"] = ([2048, 102400], 14)
        혼합["blk.0.attn_v.weight"] = ([2048, 512], b)
        혼합["blk.0.ffn_down.weight"] = ([4096, 2048], b)
        경우.append(({}, 혼합, 판))
        for k, t in (("token_embd.weight", 8), ("blk.0.attn_v.weight", 8), ("blk.0.ffn_down.weight", 11),
                     ("blk.0.ffn_gate.weight", 13 if a != 13 else 12)):
            경우.append(({}, 혼합 | {k: (혼합[k][0], t)}, None))
    경우.extend(({"exaone4." + k: v}, {}, None) for k, v in (
        ("attention.sliding_window", 4096), ("attention.sliding_window_pattern", 1), ("rope.scaling.type", "yarn"),
        ("rope.dimension_count", 32), ("attention.key_length", 128), ("attention.value_length", 128),
        ("attention.layer_norm_rms_epsilon", 1e-6), ("rope.freq_base", 10000.), ("block_count", 31),
        ("embedding_length", 5120), ("context_length", 131072), ("vocab_size", 102401)))
    경우.extend(({}, {k: v}, None) for k, v in (
        ("output.weight", 텐서["token_embd.weight"]), ("rope_freqs.weight", ([16], 0)),
        ("blk.0.attn_q_norm.weight", ([128], 0)), ("blk.0.attn_k_norm.weight", ([64], 1)),
        ("blk.0.post_attention_norm.weight", ([2048], 1)), ("blk.0.post_ffw_norm.weight", ([64], 0)),
        ("blk.0.attn_k.weight", ([2048, 512, 2], 8)), ("blk.0.ffn_up.weight", ([2048, 4096], 12)),
        ("token_embd.weight", ([2048, 102400], 30))))
    for 변경, 대체, 판 in 경우:
        with open(경로, "wb") as 파일:
            파일.write(머리텐서(list((메타 | 변경).items()), [(k, *x) for k, x in (텐서 | 대체).items()]))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 판 else 1):
            raise SystemExit(f"exaone4 {변경} {대체} — {r.stderr.decode('utf-8', 'replace')}")
        if 판:
            m = json.loads(r.stdout)
            if (m["arch"] != "exaone4" or m["module"] != f"qwen2e5{판}_2048x32x8x4096x102400_h64_EXAONE4" or
                    m["gen_opts"] != ["--헤드", "64", "--RoPE", "64", "--EXAONE4"] or not m["exact_only"] or
                    not m["vulkan_reason"] or m["kv8_ok"] or m["speculative_ok"] or m["tokenizer_reason"]):
                raise SystemExit(f"exaone4 모듈 또는 기능 판정 오류 — {m}")
    return len(경우)


def 파이4미니시험(서버, 자료):
    """머리 수는 24개지만 실제 32층이고 앞 96칸만 회전한다."""
    경로 = os.path.join(자료, "phi4-mini.gguf")
    메타 = {"general.architecture": "phi3", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "gpt-4o"}
    메타.update({"phi3." + k: v for k, v in {
        "embedding_length": 3072, "feed_forward_length": 8192, "attention.head_count": 24,
        "attention.head_count_kv": 8, "block_count": 32, "attention.layer_norm_rms_epsilon": 1e-5,
        "rope.dimension_count": 96, "rope.freq_base": 10000., "context_length": 131072,
        "attention.sliding_window": 262144, "rope.scaling.original_context_length": 4096,
        "rope.scaling.attn_factor": 1.190238118171692,
    }.items()})
    표 = "token_embd.weight"
    텐서 = {표: ([3072, 200064], 14), "output_norm.weight": ([3072], 0),
          "rope_factors_short.weight": ([48], 0), "rope_factors_long.weight": ([48], 0)}
    for i in range(32):
        텐서.update({f"blk.{i}." + k + ".weight": v for k, v in {
            "attn_qkv": ([3072, 5120], 13), "attn_output": ([3072, 3072], 12),
            "ffn_up": ([3072, 16384], 12), "ffn_down": ([8192, 3072], 14),
            "attn_norm": ([3072], 0), "ffn_norm": ([3072], 0),
        }.items()})
    경우 = [({}, {}, "K")]
    for 양자, 판 in ((8, "Q8"), (23, "KI"), (30, "W16")):
        변경 = {k: (모양, 양자) for k, (모양, t) in 텐서.items() if t}
        if 양자 == 23:
            변경[표] = 텐서[표]
        경우.append(({}, 변경, 판))
        경우.append(({}, 변경 | {"blk.31.ffn_down.weight": ([8192, 3072], 1)}, False))
        경우.append(({}, 변경 | {표: ([3072, 200064], 8 if 양자 != 8 else 14)}, False))
    # 공유 출력, QKV, o, 합친 gate/up, down의 두 형식. 마지막 층 하나가 달라도 검사한다.
    for 낱말, qkv, o, 위, 아래, 꼬리 in (
        (14, 12, 12, (11,), (12, 13), ""),          # Q3_K_M
        (14, 10, 11, (10,), (11,), "Q2K"),
        (14, 20, 20, (20,), (20,), "IQ4NL"),
        (14, 12, 12, (21,), (12, 21), "IQ3S"),
        (14, 21, 21, (21, 18), (21,), "IQ3S IQ3X"),
        (13, 18, 21, (18,), (18,), "IQ3S IQ3X"),
        (13, 22, 21, (22,), (21, 22), "IQ3S IQ2"),
        (14, 2, 2, (2,), (2, 2, 2, 2, 2, 2, 2, 3), "K낱말 Q41down"),
        (14, 3, 3, (3,), (3,), "Q41"),          # Q4_1 투영과 공유 Q6_K 낱말표
        (14, 11, 11, (11,), (11,), ""),          # Q3_K_S
        (14, 12, 13, (11,), (13,), ""),          # Q3_K_L
        (8, 10, 11, (10,), (11,), "Q8낱말 Q2K"),  # Q2_K_L
        (8, 12, 13, (11,), (13,), "Q8낱말"),     # Q3_K_XL
        (8, 13, 12, (12,), (12, 14), "Q8낱말"),
        (8, 14, 13, (13,), (13, 14), "Q8낱말"),  # Q5_K_L
        (8, 14, 14, (14,), (14,), "Q8낱말"),      # Q6_K_L
    ):
        변경 = {표: (텐서[표][0], 낱말)}
        for i in range(32):
            for 이름, 형식 in zip(("attn_qkv", "attn_output", "ffn_up", "ffn_down"),
                                (qkv, o, 위[i % len(위)], 아래[i % len(아래)])):
                k = f"blk.{i}.{이름}.weight"
                변경[k] = (텐서[k][0], 형식)
        경우.append(({}, 변경, ("Q4 " if qkv == 2 else "K ") + 꼬리))
        if qkv == 2:
            일반 = {k: (모양, 2 if t == 3 else t) for k, (모양, t) in 변경.items()}
            경우.append(({}, 일반, False))
            for 부분 in ("attn_qkv", "attn_output", "ffn_up"):
                k = f"blk.31.{부분}.weight"
                경우.append(({}, 변경 | {k: (텐서[k][0], 3)}, False))
        for 부분, 형식 in (("attn_output", 10), ("attn_qkv", 8), ("ffn_down", 1)):
            k = f"blk.31.{부분}.weight"
            경우.append(({}, 변경 | {k: (텐서[k][0], 형식)}, False))
        경우.append(({}, 변경 | {표: (텐서[표][0], 13 if 낱말 != 13 else 14)}, False))
    경우.extend(({"phi3." + k: v}, {}, False) for k, v in (
        ("rope.dimension_count", 128), ("attention.value_length", 96), ("attention.head_count_kv", 32),
        ("block_count", 33), ("context_length", 4096), ("attention.sliding_window", 4096)))
    경우.extend(({}, {k: v}, False) for k, v in (
        (표, ([3072, 32064], 14)), (표, ([3072, 200064], 12)), ("output.weight", 텐서[표]),
        ("rope_factors_long.weight", ([64], 0)), ("blk.31.attn_qkv.weight", ([3072, 4608], 13))))
    for 변경, 대체, 판 in 경우:
        with open(경로, "wb") as 파일:
            파일.write(머리텐서(list((메타 | 변경).items()), [(k, *x) for k, x in (텐서 | 대체).items()]))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 판 else 1):
            raise SystemExit(f"phi4-mini {변경} {판} {list(대체.items())[-2:]} — {r.stderr.decode('utf-8', 'replace')}")
        if 판:
            m = json.loads(r.stdout)
            종류, *추가 = 판.split()
            끝 = "".join("_" + {"Q8낱말": "Q8V", "K낱말": "K"}.get(x, x) for x in 추가)
            옵션 = ["--헤드", "128", "--RoPE", "96"] + ["--" + x for x in 추가]
            if (m["module"] != f"qwen2e5{종류}_3072x24x8x8192x200064_h128r96{끝}" or m["tokenizer_reason"] or
                    m["gen_opts"] != 옵션 or not m["exact_only"]):
                raise SystemExit(f"phi4-mini 모듈 또는 기능 판정 오류 — {m}")
    return len(경우)


def 파이3시험(서버, 자료):
    """합친 QKV · gate/up의 폭과 순서, GQA, RoPE 기본값, 변형 거부를 검사한다."""
    경로 = os.path.join(자료, "phi3.gguf")
    수 = 0
    형식들 = {  # 낱말표, 합친 QKV, 출력, 어텐션 출력, FFN down, 모듈, 선택 모듈 꼬리, 옵션
        "K": (12, 13, 14, 12, 14, "K", "", []),
        "Q8": (8, 8, 8, 8, 8, "Q8", "", []),
        "Q4_0": (2, 2, 14, 2, 3, "Q4", "_K_Q41down", ["--K낱말", "--Q41down"]),
        "Q4_1": (3, 3, 14, 3, 3, "K", "_Q41", ["--Q41"]),
        "Q8V": (8, 13, 8, 12, 14, "K", "_Q8V", ["--Q8낱말"]),
        "Q8V_Q2": (8, 10, 8, 11, 11, "K", "_Q8V_Q2K", ["--Q8낱말", "--Q2K"]),
        "KI": (23, 23, 14, 23, 23, "KI", "", []),
        "W16": (1, 1, 1, 1, 1, "W16", "", []),
        "IQ3_S": (21, 12, 14, 12, 21, "K", "_IQ3S_IQ3E", ["--IQ3S", "--IQ3S낱말"]),
        "IQ4_NL": (20, 20, 14, 20, 20, "K", "_IQ4NL_IQ4E", ["--IQ4NL", "--IQ4NL낱말"]),
        "IQ3_XS": (21, 21, 14, 21, 21, "K", "_IQ3S_IQ3E_IQ3X", ["--IQ3S", "--IQ3S낱말", "--IQ3X"]),
        "IQ3_XXS": (21, 18, 13, 21, 18, "K", "_IQ3S_IQ3E_IQ3X", ["--IQ3S", "--IQ3S낱말", "--IQ3X"]),
        "IQ2_M": (21, 22, 13, 21, 22, "K", "_IQ3S_IQ3E_IQ2", ["--IQ3S", "--IQ3S낱말", "--IQ2"]),
        "IQ2_S": (21, 17, 13, 21, 17, "K", "_IQ3S_IQ3E_IQ2", ["--IQ3S", "--IQ3S낱말", "--IQ2"]),
        "IQ2_XS": (10, 17, 13, 17, 10, "K", "_Q2K_Q2E_IQ2", ["--Q2K", "--Q2K낱말", "--IQ2"]),
        "IQ2_XXS": (10, 16, 13, 16, 10, "K", "_Q2K_Q2E_IQ2_IQ2XX", ["--Q2K", "--Q2K낱말", "--IQ2", "--IQ2XX"]),
        "Q3_K": (11, 12, 14, 12, 13, "K", "", []),
        "Q2_K": (10, 10, 14, 11, 11, "K", "_Q2K_Q2E", ["--Q2K", "--Q2K낱말"]),
    }
    for 미니, 형식 in [(m, k) for m in (True, False) for k in 형식들 if not (m and k in ("Q8V", "Q8V_Q2", "Q4_0"))]:
        d, h, kv, f, v, ctx = (3072, 32, 32, 8192, 32064, 4096) if 미니 else (5120, 40, 10, 17920, 100352, 16384)
        메타 = {"general.architecture": "phi3", "tokenizer.ggml.model": "llama" if 미니 else "gpt2"}
        if not 미니:
            메타.update({"tokenizer.ggml.pre": "dbrx", "phi3.rope.freq_base": 250000.0})
        메타.update({"phi3." + k: x for k, x in {
            "embedding_length": d, "attention.head_count": h, "attention.head_count_kv": kv,
            "block_count": 1, "feed_forward_length": f, "attention.layer_norm_rms_epsilon": 1e-5,
            "context_length": ctx,
        }.items()})
        a, b, c, o, down, 판, 꼬리, 추가 = 형식들[형식]
        up = {"Q8V": 12, "Q8V_Q2": 10, "IQ3_XS": 18, "IQ3_XXS": 18, "IQ2_M": 22, "IQ2_S": 17, "IQ2_XS": 17, "IQ2_XXS": 16}.get(형식, a)
        qkv = "blk.0.attn_qkv.weight"
        gu = "blk.0.ffn_up.weight"
        텐서 = {"token_embd.weight": ([d, v], a), "output.weight": ([d, v], c), "output_norm.weight": ([d], 0),
              "blk.0.attn_norm.weight": ([d], 0), "blk.0.ffn_norm.weight": ([d], 0),
              qkv: ([d, d + 2 * kv * (d // h)], b), "blk.0.attn_output.weight": ([d, d], o),
              gu: ([d, f * 2], up), "blk.0.ffn_down.weight": ([f, d], down)}
        경우 = [
            ({}, {}, True),
            ({"phi3.rope.scaling.type": "longrope"}, {}, False),
            ({"phi3.rope.dimension_count": 64}, {}, False),
            ({"phi3.attention.sliding_window": 1024}, {}, False),
            ({"phi3.attention.layer_norm_rms_epsilon": 1e-6}, {}, False),
            ({"phi3.context_length": 131072}, {}, False),
            ({"phi3.block_count": h + 1}, {}, False),
            ({}, {qkv: ([d, d * (2 if 미니 else 3)], b)}, False),
            ({}, {gu: ([d, f], a)}, False),
            ({}, {gu: ([d, f * 2], 12 if 형식 in ('Q8', 'W16') else 8)}, False),
            ({}, {gu: ([d, f * 2, 2], a)}, False),
            ({}, {"blk.0.attn_qkv.bias": ([d], 0)}, False),
        ]
        if 형식 == "Q4_0":
            경우.extend([({}, {qkv: ([d, d + 2 * kv * (d // h)], 3)}, False),
                       ({}, {gu: ([d, f * 2], 3)}, False),
                       ({}, {"blk.0.attn_output.weight": ([d, d], 3)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 2)}, False),
                       ({}, {"token_embd.weight": ([d, v], 3)}, False),
                       ({}, {"output.weight": ([d, v], 2)}, False)])
        if 형식 == "Q4_1":
            for key in (qkv, gu, "blk.0.attn_output.weight", "blk.0.ffn_down.weight", "token_embd.weight"):
                경우.extend([({}, {key: (텐서[key][0], t)}, False) for t in (2, 7, 12)])
            경우.extend([({}, {"output.weight": ([d, v], t)}, False) for t in (3, 13)])
            if 미니:
                경우 = [(변경, 대체, False) for 변경, 대체, _ in 경우]
        if 형식 == "IQ4_NL":
            경우.extend([({}, {"output.weight": ([d, v], t)}, False) for t in (20, 13)])
            경우.append(({}, {gu: ([d, 2 * f], 23)}, False))
        if 형식 in ("IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S"):
            경우.extend([({}, {"blk.0.attn_output.weight": ([d, d], up)}, False),
                       ({}, {"output.weight": ([d, v], up)}, False),
                       ({}, {"token_embd.weight": ([d, v], 10)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 22 if up == 18 else 18)}, False)])
        if 형식 in ("IQ2_XS", "IQ2_XXS"):
            # Q2_K는 낱말표와 down만 허용한다. IQ2_XS와 IQ2_XXS의 블록 크기는 다르다.
            다른 = 16 if b == 17 else 17
            경우.extend([({}, {"blk.0.ffn_down.weight": ([f, d], b)}, True),
                       ({}, {"output.weight": ([d, v], 14)}, False),
                       ({}, {"token_embd.weight": ([d, v], 21)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 다른)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 11)}, False)])
            for key in (qkv, gu, "blk.0.attn_output.weight"):
                경우.extend([({}, {key: (텐서[key][0], t)}, False) for t in (10, 22, 다른, 12)])
            if not 미니 and 형식 == "IQ2_XXS":
                경우 = [(변경, 대체, False) for 변경, 대체, _ in 경우]
        if 형식 == "Q8V":
            경우.extend([({}, {gu: ([d, f * 2], t)}, False) for t in (1, 21, 23)])
            경우.append(({}, {gu: ([d, f * 2], 11)}, True))
            경우.extend([({}, {"output.weight": ([d, v], 14)}, False),
                       ({}, {qkv: ([d, d + 2 * kv * (d // h)], 8)}, False),
                       ({}, {"blk.0.attn_output.weight": ([d, d], 8)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 12)}, True)])
        if 형식 == "Q8V_Q2":
            경우.extend([({}, {"blk.0.attn_output.weight": ([d, d], 10)}, False),
                       ({}, {"blk.0.ffn_down.weight": ([f, d], 10)}, False),
                       ({}, {"output.weight": ([d, v], 14)}, False),
                       ({}, {gu: ([d, f * 2], 21)}, False)])
        if 형식 == "Q8" and 미니:
            경우.append(({}, {qkv: ([d, 3 * d], 13), gu: ([d, f * 2], 12),
                            "blk.0.attn_output.weight": ([d, d], 12), "blk.0.ffn_down.weight": ([f, d], 14)}, False))
        if 형식 in ("IQ3_S", "Q2_K"):
            경우.extend([({}, {"output.weight": ([d, v], a)}, False),
                       ({}, {gu: ([d, f * 2], 21 if a == 10 else 10)}, False),
                       ({}, {"token_embd.weight": ([d, v], 11)}, False)])
        if 형식 == "Q2_K":
            경우.append(({}, {"blk.0.ffn_down.weight": ([f, d], 10)}, False))
        if 형식 == "Q3_K":
            경우.extend([({}, {"output.weight": ([d, v], t)}, False) for t in (11, 12, 23)])
            경우.extend([({}, {gu: ([d, f * 2], t)}, False) for t in (1, 10, 21, 23)])
            경우.append(({}, {"blk.0.ffn_down.weight": ([f, d], 12)}, True))
        if 형식 == "K":
            긴 = {"phi3.context_length": 131072, "phi3.rope.freq_base": 10000.0,
                 "phi3.attention.sliding_window": 262144, "phi3.rope.scaling.original_context_length": 4096,
                 "phi3.rope.scaling.attn_factor": 1.190238118171692}
            짧은표, 긴표 = "rope_factors_short.weight", "rope_factors_long.weight"
            표 = {짧은표: ([48], 0), 긴표: ([48], 0)}
            경우.append((긴, 표, 미니))
            if 미니:
                경우.extend([(긴 | {키: 값}, 표, False) for 키, 값 in (
                    ("phi3.rope.freq_base", 100000.0), ("phi3.rope.scaling.factor", 32.0),
                    ("phi3.rope.scaling.original_context_length", 2048), ("phi3.attention.sliding_window", 4096),
                    ("phi3.rope.scaling.type", "yarn"), ("phi3.rope.scaling.attn_factor", 1.0),
                    ("phi3.rope.dimension_count", 64), ("phi3.context_length", 4096))])
                for 이름 in (짧은표, 긴표):
                    경우.append((긴, {이름: 표[이름]}, False))
                    경우.extend([(긴, 표 | {이름: 값}, False) for 값 in (([24], 0), ([48], 1), ([24, 2], 0))])
                경우.append(({k: v for k, v in 긴.items() if k != "phi3.rope.scaling.attn_factor"}, 표, False))
        for 변경, 대체, 통과 in 경우:
            with open(경로, "wb") as 파일:
                파일.write(머리텐서(list((메타 | 변경).items()),
                                [(k, *x) for k, x in (텐서 | 대체).items()]))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            if r.returncode != (0 if 통과 else 1):
                raise SystemExit(f"phi3 {d} {a} {변경} {대체} — {r.stderr.decode('utf-8', 'replace')}")
            if 통과:
                m = json.loads(r.stdout)
                모듈 = f"qwen2e5{판}_{d}x{h}x{kv}x{f}x{v}" + ("_h96" if 미니 else "") + 꼬리
                옵션 = (["--헤드", "96", "--RoPE", "96"] if 미니 else []) + 추가
                if 형식 in ("IQ2_XS", "IQ2_XXS", "Q4_1") and m["quant"] != 형식:
                    raise SystemExit(f"phi3 양자화 표시 오류 — {m}")
                if (m["module"] != 모듈 or m["gen_opts"] != 옵션 or m["arch"] != "phi3" or
                        not m["exact_only"] or not m["vulkan_reason"] or m["kv8_ok"] or m["speculative_ok"]):
                    raise SystemExit(f"phi3 모듈 또는 기능 판정 오류 — {m}")
            수 += 1
    return 수


def 큐35혼합시험(서버, 자료):
    """9B KI 모듈의 입력·출력, 전용 판과 QKV · gate/up 분리 조건."""
    기본 = {"block_count": 5, "nextn_predict_layers": 1, "context_length": 262144,
          "embedding_length": 4096, "feed_forward_length": 12288,
          "attention.head_count": 16, "attention.head_count_kv": 4, "attention.layer_norm_rms_epsilon": 1e-6,
          "attention.key_length": 256, "attention.value_length": 256, "rope.freq_base": 1e7, "rope.dimension_count": 64,
          "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 32,
          "ssm.inner_size": 4096, "full_attention_interval": 4}
    # GGUF 형식 번호 10 Q2_K, 18 IQ3_XXS, 21 IQ3_S, 23 IQ4_XS.
    경우 = [
        (True, {}, {}), (True, {"blk.0.ffn_gate.weight": 23, "blk.3.attn_q.weight": 21}, {}),
        (True, {"blk.3.attn_k.weight": 8, "blk.3.attn_v.weight": 14}, {"block_count": 33}),
        (False, {"token_embd.weight": 18}, {}), (False, {"output.weight": 18}, {}),
        (False, {"output.weight": None}, {}), (False, {"blk.3.attn_v.weight": 14}, {}),
        (False, {"blk.3.ffn_up.weight": 21}, {}), (False, {"blk.3.attn_q.weight": 10}, {}),
        (False, {"blk.0.ssm_beta.weight": 21}, {}), (False, {"blk.1.attn_gate.weight": 1}, {}),
        (False, {"blk.2.ssm_out.weight": 18}, {}), (False, {"blk.3.ffn_down.weight": 10}, {}),
        (False, {"blk.3.attn_k.weight": 23}, {}), (False, {}, {"feed_forward_length": 12544}),
        (False, {}, {"attention.head_count_kv": 2}),
    ]
    # Ingot-I · III의 IQ3_XXS 입출력은 Q2_K 낱말표를 쓸 때와 달리 ssm_out을 Q6_K로 제한한다.
    초소 = {"token_embd.weight": 18, "output.weight": 18, "blk.3.attn_output.weight": 18,
          **{f"blk.{l}.ssm_out.weight": 14 for l in range(3)}}
    경우.extend([(True, 초소, {}), (True, {**초소, "blk.3.attn_output.weight": 23}, {}),
               (False, {**초소, "blk.0.ssm_out.weight": 23}, {}), (False, {**초소, "blk.0.ssm_out.weight": 18}, {}),
               (False, {**초소, "blk.3.attn_output.weight": 14}, {}), (False, {**초소, "output.weight": None}, {}),
               (False, {**초소, "output.weight": 21}, {}), (False, {**초소, "token_embd.weight": 21}, {}),
               (False, {**초소, "blk.3.attn_k.weight": 18}, {}), (False, {**초소, "blk.3.ffn_up.weight": 21}, {}),
               (False, 초소, {"attention.head_count_kv": 2}), (False, 초소, {"feed_forward_length": 12544})])
    경로 = os.path.join(자료, "qwen35-mixed-iq.gguf")
    for i, (통과, 형식, 설정) in enumerate(경우):
        값 = {**기본, **설정}
        메타 = [("general.architecture", "qwen35"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen35")]
        메타.extend(("qwen35." + k, v) for k, v in 값.items())
        확장, kv = 값["feed_forward_length"], 256 * 값["attention.head_count_kv"]
        층수 = 값["block_count"] - 1
        목록 = [("token_embd.weight", [4096, 248320], 10), ("output.weight", [4096, 248320], 23),
              ("output_norm.weight", [4096], 0)]
        for l in range(층수):
            행렬 = [("attn_norm.weight", [4096], 0), ("post_attention_norm.weight", [4096], 0),
                  ("ffn_gate.weight", [4096, 확장], 21), ("ffn_up.weight", [4096, 확장], 23 if l == 3 else 21),
                  ("ffn_down.weight", [확장, 4096], 18)]
            if l % 4 == 3:
                행렬 += [("attn_q.weight", [4096, 8192], 18), ("attn_k.weight", [4096, kv], 14),
                       ("attn_v.weight", [4096, kv], 8), ("attn_output.weight", [4096, 4096], 21),
                       ("attn_q_norm.weight", [256], 0), ("attn_k_norm.weight", [256], 0)]
            else:
                행렬 += [("attn_qkv.weight", [4096, 8192], 21), ("attn_gate.weight", [4096, 4096], 18),
                       ("ssm_alpha.weight", [4096, 32], 14), ("ssm_beta.weight", [4096, 32], 8),
                       ("ssm_out.weight", [4096, 4096], 23), ("ssm_conv1d.weight", [4, 8192], 0),
                       ("ssm_a", [32], 0), ("ssm_dt.bias", [32], 0), ("ssm_norm.weight", [128], 0)]
            목록.extend((f"blk.{l}.{n}", d, t) for n, d, t in 행렬)
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, [(n, d, 형식.get(n, t)) for n, d, t in 목록 if 형식.get(n, t) is not None]))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 통과 else 1):
            raise SystemExit(f"qwen35 혼합 IQ {i} 판정 오류 — {r.stderr.decode('utf8', 'replace')}")
        if 통과:
            m = json.loads(r.stdout)
            꼬리, 옵션 = ("XE", ["--IQ3X낱말"]) if 형식.get("token_embd.weight") == 18 else ("Q2E", ["--Q2K", "--Q2K낱말"])
            if (m["module"] != "qwen35KI_4096x16x4x12288x248320_GU_QKV_IQ3S_IQ3X_" + 꼬리
                    or m["gen_opts"] != ["--분리GU", "--분리QKV", "--IQ3S", "--IQ3X", *옵션]
                    or m["quant"] != "KI" or m["layers"] != 층수 or not m["exact_only"] or not m["vulkan_reason"]):
                raise SystemExit(f"qwen35 혼합 IQ {i} 모듈 오류 — {m}")
    print(f"통과  qwen35 9B Q2_K · IQ3_XXS 낱말표와 혼합 IQ {len(경우)} 가지")
    return len(경우)


def 큐35살루키시험(서버, 자료, 메타, 층):
    """IQ1_M 낱말표와 IQ3_S 출력. Q8_0은 GDN α · β에만 쓴다."""
    # GGUF 형식 번호 19 IQ1_S, 29 IQ1_M, 16/17/22 IQ2_XXS/XS/S, 10 Q2_K.
    기본 = {"attn_qkv.weight": 19, "attn_gate.weight": 22, "ssm_out.weight": 10,
          "attn_q.weight": 10, "attn_k.weight": 17, "attn_v.weight": 12, "attn_output.weight": 29,
          "ffn_gate.weight": 21, "ffn_up.weight": 21, "ffn_down.weight": 16}
    경우 = [
        (True, {}, {}, 4), (True, {"blk.3.attn_k.weight": 10, "blk.3.attn_v.weight": 29}, {}, 4),
        (True, {"blk.3.attn_q.weight": 16, "blk.3.attn_k.weight": 18, "blk.3.attn_v.weight": 18}, {}, 64),
        (True, {"blk.0.ffn_gate.weight": 12, "blk.1.ffn_up.weight": 17, "blk.0.ssm_out.weight": 23},
         {"nextn_predict_layers": 1}, 64),
        (False, {"token_embd.weight": 19}, {}, 4), (False, {"output.weight": 18}, {}, 4),
        (False, {"output.weight": None}, {}, 4), (False, {"blk.3.ffn_up.weight": 21}, {}, 4),
        (False, {"blk.3.attn_q.weight": 22}, {}, 4), (False, {"blk.3.attn_k.weight": 19}, {}, 4),
        (False, {"blk.3.attn_v.weight": 8}, {}, 4), (False, {"blk.3.attn_output.weight": 10}, {}, 4),
        (False, {"blk.2.ssm_out.weight": 29}, {}, 4), (False, {"blk.0.ssm_beta.weight": 14}, {}, 4),
        (False, {"blk.1.attn_gate.weight": 23}, {}, 4), (False, {"blk.1.attn_qkv.weight": 8}, {}, 4),
        (False, {"blk.0.ffn_down.weight": 10}, {}, 4), (False, {"blk.1.ffn_gate.weight": 23}, {}, 4),
        (False, {"blk.1.ffn_up.weight": 12}, {}, 4), (False, {}, {"attention.head_count_kv": 2}, 4),
        (False, {}, {"feed_forward_length": 16384}, 4), (False, {}, {"ssm.group_count": 8}, 4),
    ]
    경로 = os.path.join(자료, "qwen35-saluki.gguf")
    for i, (통과, 변경, 설정, 층수) in enumerate(경우):
        값 = dict(메타)
        값.update(("qwen35." + k, v) for k, v in 설정.items())
        값["qwen35.block_count"] = 층수 + 설정.get("nextn_predict_layers", 0)
        목록 = [("token_embd.weight", [5120, 248320], 29), ("output.weight", [5120, 248320], 21), 층[0]]
        for 시작 in range(0, 층수, 4):
            for 이름, 모양, 형식 in 층[1:]:
                _, l, 꼬리 = 이름.split(".", 2)
                목록.append((f"blk.{시작 + int(l)}.{꼬리}", 모양, 기본.get(꼬리, 형식)))
        판 = {"blk.3.ffn_up.weight": 10, **변경}
        with open(경로, "wb") as f:
            f.write(머리텐서(list(값.items()), [(n, d, 판.get(n, t)) for n, d, t in 목록 if 판.get(n, t) is not None]))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 통과 else 1):
            raise SystemExit(f"Saluki {i} 판정 오류 — {r.stderr.decode('utf8', 'replace')}")
        if 통과:
            m = json.loads(r.stdout)
            if (m["module"] != "qwen35KI_5120x24x4x17408x248320_GU_IQ1M_IQ2_IQ3_Q2K"
                    or m["gen_opts"] != "--분리GU --IQ1 --IQ1M낱말 --IQ2 --IQ2XX --IQ3S --IQ3X --Q2K".split()
                    or m["quant"] != "KI" or m["layers"] != 층수 or not m["exact_only"] or not m["vulkan_reason"]
                    or m["kv8_ok"] or m["fast_attention_ok"]):
                raise SystemExit(f"Saluki {i} 모듈 오류 — {m}")
    print(f"통과  qwen35 27B IQ1_M 낱말표와 혼합 IQ {len(경우)} 가지")
    return len(경우)


def 큐35출력시험(서버, 자료):
    """Qwen3.8 27B 모양의 GDN 세 층과 어텐션 한 층. 별도 출력과 낱말표를 구별한다."""
    메타 = [("general.architecture", "qwen35"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen35")]
    메타 += [("qwen35." + k, v) for k, v in {
        "block_count": 4, "context_length": 262144, "embedding_length": 5120, "feed_forward_length": 17408,
        "attention.head_count": 24, "attention.head_count_kv": 4, "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.key_length": 256, "attention.value_length": 256, "rope.freq_base": 1e7, "rope.dimension_count": 64,
        "ssm.conv_kernel": 4, "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 48,
        "ssm.inner_size": 6144, "full_attention_interval": 4,
    }.items()]
    층 = [("output_norm.weight", [5120], 0)]
    for l in range(4):
        공통 = [("attn_norm.weight", [5120], 0), ("post_attention_norm.weight", [5120], 0),
              ("ffn_gate.weight", [5120, 17408], 12), ("ffn_up.weight", [5120, 17408], 12),
              ("ffn_down.weight", [17408, 5120], 12)]
        if l == 3:
            추가 = [("attn_q.weight", [5120, 12288], 8), ("attn_k.weight", [5120, 1024], 8),
                  ("attn_v.weight", [5120, 1024], 8), ("attn_output.weight", [6144, 5120], 14),
                  ("attn_q_norm.weight", [256], 0), ("attn_k_norm.weight", [256], 0)]
        else:
            추가 = [("attn_qkv.weight", [5120, 10240], 8), ("attn_gate.weight", [5120, 6144], 8),
                  ("ssm_alpha.weight", [5120, 48], 8), ("ssm_beta.weight", [5120, 48], 8),
                  ("ssm_out.weight", [6144, 5120], 8), ("ssm_conv1d.weight", [4, 10240], 0),
                  ("ssm_a", [48], 0), ("ssm_dt.bias", [48], 0), ("ssm_norm.weight", [128], 0)]
        층.extend((f"blk.{l}.{k}", dims, t) for k, dims, t in 공통 + 추가)
    경우 = [(12, 14, True), (12, 8, True), (12, None, True), (8, 8, True), (8, None, True), (8, 14, True), (2, 14, False), (12, 2, False)]
    for 표, 출력, 통과 in 경우:
        텐서 = [("token_embd.weight", [5120, 248320], 표)] + 층
        if 출력 is not None:
            텐서.append(("output.weight", [5120, 248320], 출력))
        경로 = os.path.join(자료, "qwen35.gguf")
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 통과 else 1) or (not 통과 and "낱말표".encode() not in r.stderr):
            raise SystemExit(f"qwen35 낱말표 {표} · 출력 {출력} 판정 오류 — {r.stderr.decode('utf-8', 'replace')}")
        if 통과:
            m = json.loads(r.stdout)
            이름 = "qwen35K_5120x24x4x17408x248320" + ("_Q8V" if 표 == 8 else "")
            if m["module"] != 이름 or m["gen_opts"] != (["--Q8낱말"] if 표 == 8 else []):
                raise SystemExit(f"qwen35 낱말표 모듈 오류 — {m}")
    # 한 층만 분리하더라도 별도 모듈을 사용한다. 첫 gate가 Q8_0인 경우와 마지막 어텐션 층도 검사한다.
    분리 = [(0, 23, 13, "KI"), (3, 12, 23, "KI"), (0, 8, 14, "K"), (2, 13, 8, "K"),
          (1, 14, 14, "K"), (2, 8, 8, "K"), (3, 12, 1, None), (1, 2, 13, None)]
    분리 = [(l, gate, up, 판, 12) for l, gate, up, 판 in 분리] + [(3, 23, 13, "KI", 8)]
    for l, gate, up, 판, 표 in 분리:
        변경 = {f"blk.{l}.ffn_gate.weight": gate, f"blk.{l}.ffn_up.weight": up}
        텐서 = [("token_embd.weight", [5120, 248320], 표), ("output.weight", [5120, 248320], 8)]
        텐서.extend((이름, 크기, 변경.get(이름, t)) for 이름, 크기, t in 층)
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 판 else 1):
            raise SystemExit(f"qwen35 {l}층 gate {gate} · up {up} 판정 오류 — {r.stderr.decode('utf-8', 'replace')}")
        if 판:
            o = json.loads(r.stdout)
            모듈 = f"qwen35{판}_5120x24x4x17408x248320" + ("_GU" if gate != up else "")
            옵션 = ["--분리GU"] if gate != up else []
            if 표 == 8:
                모듈 += "_Q8V"
                옵션.append("--Q8낱말")
            if o["module"] != 모듈 or o["gen_opts"] != 옵션:
                raise SystemExit(f"qwen35 {l}층 gate {gate} · up {up} 모듈 오류 — {o}")
    print(f"통과  qwen35 혼합 출력 {len(경우)} 가지 · gate와 up {len(분리)} 가지")
    return (len(경우) + len(분리) + 큐35혼합시험(서버, 자료) + 큐35살루키시험(서버, 자료, 메타, 층)
            + 큐35첫Q8시험(서버, 자료, 메타, 층)
            + 큐35전문가낱말시험(서버, 자료, 메타, 층)
            + 큐35구간시험(서버, 자료, 메타, 층, False))


def 큐35첫Q8시험(서버, 자료, 메타, 층):
    """첫 gate로는 알 수 없는 뒤쪽 투영과 Qwen3.8 27B Q8_K_P의 BF16 어텐션 · 출력."""
    경로 = os.path.join(자료, "qwen35-첫Q8.gguf")
    qkv = {f"blk.3.attn_{k}.weight": 30 for k in "qkv"}
    경우 = [
        ({}, 8, "Q8"), ({"blk.0.ssm_beta.weight": 0}, 8, "Q8W"),
        (qkv, 30, "KW16"), (qkv, 8, "KW16"), ({}, 30, "KW16"),
        ({"blk.3.attn_output.weight": 14}, 8, "K"),
        ({"blk.1.attn_qkv.weight": 12}, 8, "K"), ({"blk.1.attn_gate.weight": 13}, 8, "K"),
        ({"blk.2.ssm_out.weight": 14}, 8, "K"), ({"blk.2.ffn_down.weight": 13}, 8, "K"),
        ({"blk.2.ffn_gate.weight": 12, "blk.2.ffn_up.weight": 12}, 8, "K"),
        ({"blk.2.ffn_down.weight": 2}, 8, None), (qkv, 2, None),
    ]
    for 변경, 출력, 판 in 경우:
        텐서 = [("token_embd.weight", [5120, 248320], 8), ("output.weight", [5120, 248320], 출력)]
        텐서.extend((n, d, 변경.get(n, 8 if t in (12, 14) else t)) for n, d, t in 층)
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 텐서))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (1 if 판 is None else 0):
            raise SystemExit(f"qwen35 첫 Q8_0 {변경} · 출력 {출력} — {r.stderr.decode('utf8', 'replace')}")
        if 판 is None:
            continue
        m = json.loads(r.stdout)
        꼬리 = "_W16" if 판 == "Q8W" else "_Q8V" if 판.startswith("K") else ""
        옵션 = (["--W16"] if "W" in 판 else []) + (["--Q8낱말"] if 판.startswith("K") else [])
        이름 = "qwen35" + ("Q8" if 판 == "Q8W" else 판) + "_5120x24x4x17408x248320" + 꼬리
        if m["module"] != 이름 or m["gen_opts"] != 옵션:
            raise SystemExit(f"qwen35 첫 Q8_0 {변경} · 출력 {출력} 모듈 오류 — {m}")
    print(f"통과  qwen35 첫 gate Q8_0 {len(경우)}가지")
    return len(경우)


def 큐35구간시험(서버, 자료, 메타, 층, 전문가):
    """Q8_0의 위치 여섯 가지, 기존 K 구간, 첫 층의 Q8_0 gate와 잘못된 형식."""
    경우 = [(8, 12, 14), (12, 8, 14), (12, 14, 8), (8, 8, 12), (8, 12, 8), (12, 8, 8),
          (12, 13, 14), (2, 12, 8), (8, 3, 12), (8, 12, 7)]
    구조 = "qwen35moe" if 전문가 else "qwen35"
    경로 = os.path.join(자료, 구조 + "-구간.gguf")
    for qkv in 경우:
        변경 = {f"blk.3.attn_{k}.weight": t for k, t in zip("qkv", qkv)}
        공유 = qkv == (8, 12, 8)
        첫층 = qkv == (12, 8, 14)
        if 공유 and not 전문가:
            변경["blk.3.ffn_up.weight"] = 13
        if 첫층:
            for k in ("gate", "up"):
                이름 = k + ("_shexp" if 전문가 else "")
                변경[f"blk.0.ffn_{이름}.weight"] = 8
        목록 = [(n, d, 변경.get(n, t)) for n, d, t in 층]
        목록.append(("token_embd.weight", [5120, 248320], 8 if 공유 else 12))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        허용 = all(t in (8, 12, 13, 14) for t in qkv)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"{구조} qkv {qkv} 판정 오류 — {r.stderr.decode('utf8', 'replace')}")
        if not 허용:
            continue
        m = json.loads(r.stdout)
        모듈 = ("qwen35moeKW16_5120x24x4x512x248320_MoEK" if 전문가 else "qwen35K_5120x24x4x17408x248320")
        옵션 = ["--W16", "--MoE", "K"] if 전문가 else []
        if 공유 and not 전문가:
            모듈 += "_GU"
            옵션.append("--분리GU")
        if 공유:
            모듈 += "_Q8V"
            옵션.append("--Q8낱말")
        if 8 in qkv:
            모듈 += "_QKV"
            옵션.append("--분리QKV")
        if m["module"] != 모듈 or m["gen_opts"] != 옵션:
            raise SystemExit(f"{구조} qkv {qkv} 모듈 오류 — {m}")
    print(f"통과  {구조} 어텐션 구간 {len(경우)}가지")
    return len(경우)


def 큐35전문가낱말시험(서버, 자료, 메타, 층):
    """위 GDN과 어텐션에 라우터, 공유 전문가, 선택 전문가를 붙인다."""
    정보 = [(k.replace("qwen35.", "qwen35moe."), "qwen35moe" if k == "general.architecture" else v)
          for k, v in 메타 if k != "qwen35.feed_forward_length"]
    정보 += [("qwen35moe.expert_count", 256), ("qwen35moe.expert_used_count", 8),
           ("qwen35moe.expert_feed_forward_length", 512), ("qwen35moe.expert_shared_feed_forward_length", 512)]
    공통 = [(n, d, t) for n, d, t in 층 if ".ffn_" not in n]
    for l in range(4):
        공통.extend((f"blk.{l}.{k}.weight", d, t) for k, d, t in [
            ("ffn_gate_inp", [5120, 256], 0), ("ffn_gate_inp_shexp", [5120], 0),
            ("ffn_gate_shexp", [5120, 512], 12), ("ffn_up_shexp", [5120, 512], 12),
            ("ffn_down_shexp", [512, 5120], 8), ("ffn_gate_exps", [5120, 512, 256], 12),
            ("ffn_up_exps", [5120, 512, 256], 12), ("ffn_down_exps", [512, 5120, 256], 12),
        ])
    경우 = [(8, None, 12), (8, 14, 12), (8, 8, 8), (12, 8, 12), (2, 8, 12)]
    경로 = os.path.join(자료, "qwen35moe-낱말.gguf")
    for 표, 출력, 전문가 in 경우:
        목록 = [(n, d, 전문가 if "_exps." in n else t) for n, d, t in 공통]
        목록.append(("token_embd.weight", [5120, 248320], 표))
        if 출력 is not None:
            목록.append(("output.weight", [5120, 248320], 출력))
        with open(경로, "wb") as f:
            f.write(머리텐서(정보, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (1 if 표 == 2 else 0):
            raise SystemExit(f"qwen35moe 낱말 {표} · 출력 {출력} · 전문가 {전문가} — {r.stderr.decode('utf8', 'replace')}")
        if 표 == 2:
            continue
        m = json.loads(r.stdout)
        이름 = "qwen35moeKW16_5120x24x4x512x248320_MoE" + ("Q8" if 전문가 == 8 else "K")
        옵션 = ["--W16", "--MoE", "Q8_0" if 전문가 == 8 else "K"]
        if 표 == 8:
            이름 += "_Q8V"
            옵션.append("--Q8낱말")
        if m["module"] != 이름 or m["gen_opts"] != 옵션 or m["experts"] != 256 or m["experts_used"] != 8:
            raise SystemExit(f"qwen35moe 낱말표 모듈 오류 — {m}")
    # 35B K_L에는 낱말표와 출력이 따로 있고, 어텐션의 k · v에 Q8_0이 섞인다.
    분리 = [(12, 12, "K"), (13, 13, "K"), (14, 8, "K8")]
    for q, down, 판 in 분리:
        변경 = {"blk.3.attn_q.weight": q, "blk.3.attn_k.weight": 8, "blk.3.attn_v.weight": 8,
              "blk.3.ffn_down_exps.weight": down}
        목록 = [(n, d, 변경.get(n, q if "_exps." in n else t)) for n, d, t in 공통]
        목록 += [(n, [5120, 248320], 8) for n in ("token_embd.weight", "output.weight")]
        with open(경로, "wb") as f:
            f.write(머리텐서(정보, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        m = json.loads(r.stdout) if not r.returncode else {}
        이름 = f"qwen35moeKW16_5120x24x4x512x248320_MoE{판}_Q8V_QKV"
        if m.get("module") != 이름 or m["gen_opts"] != ["--W16", "--MoE", 판, "--Q8낱말", "--분리QKV"]:
            raise SystemExit(f"qwen35moe K_L {q} · down {down} — {m or r.stderr.decode('utf8', 'replace')}")
    # UD-K_XL은 뒤쪽 전문가에서 한 단계 큰 형식을 쓴다. 3.5 Q6만 GDN의 세 행렬이 F16이다.
    큰판 = [(12, 13, 14, 8), (13, 14, 8, 8), (14, 8, 8, 8), (14, 8, 8, 1)]
    for gate, down, 끝down, gdn in 큰판:
        판 = "K8" if 끝down == 8 else "K"
        목록 = []
        for n, d, t in 공통:
            if "_exps." in n:
                끝 = n.startswith("blk.3.")
                if "down" in n:
                    t = 끝down if 끝 else down
                else:
                    t = down if 끝 else gate
            elif n.endswith(("ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight")):
                t = gdn
            elif t in (12, 13, 14):
                t = 8
            목록.append((n, d, t))
        목록 += [(n, [5120, 248320], 8) for n in ("token_embd.weight", "output.weight")]
        with open(경로, "wb") as f:
            f.write(머리텐서(정보, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        m = json.loads(r.stdout) if not r.returncode else {}
        이름 = f"qwen35moeQ8_5120x24x4x512x248320_MoE{판}"
        옵션 = ["--MoE", 판, "--W16"]
        if gdn == 1:
            이름 = f"qwen35moeKW16_5120x24x4x512x248320_MoE{판}_Q8V"
            옵션 = ["--W16", "--MoE", 판, "--Q8낱말"]
        if m.get("module") != 이름 or m["gen_opts"] != 옵션:
            raise SystemExit(f"qwen35moe K_XL {gate} · GDN {gdn} — {m or r.stderr.decode('utf8', 'replace')}")
    # 첫 층만 보고 판을 고르면 뒤쪽의 Q8_0 down 또는 gate/up에서 실패한다.
    혼합 = [(13, 13, 13, 8, True), (14, 8, 8, 14, True), (8, 13, 13, 14, True),
          (13, 8, 13, 8, False), (8, 1, 1, 8, True), (8, 1, 8, 8, False), (8, 1, 1, 1, False),
          (8, 30, 30, 30, True), (8, 30, 30, 8, True), (8, 8, 8, 30, True),
          (8, 30, 8, 30, False), (8, 30, 30, 1, False), (8, 1, 1, 30, False),
          (13, 30, 30, 30, False), (8, 30, 30, 14, False), (8, 0, 0, 8, False),
          (13, 1, 1, 8, False), (13, 8, 8, 6, False), (13, 8, 8, 23, False),
          (23, 23, 23, 23, True), (14, 23, 23, 12, True), (14, 14, 14, 23, True),
          (23, 13, 13, 14, True), (23, 23, 23, 8, False), (8, 23, 23, 14, False),
          (23, 23, 13, 23, False), (23, 1, 1, 8, False), (13, 21, 21, 23, False),
          (39, 13, 13, 14, True), (39, 39, 39, 13, True), (13, 39, 39, 14, True),
          (39, 39, 13, 13, False), (39, 39, 39, 39, False), (39, 39, 39, 8, False),
          (39, 14, 14, 13, False), (39, 39, 39, 7, False), (8, 39, 39, 13, False),
          (21, 21, 21, 23, True), (21, 21, 21, 14, True), (21, 21, 21, 13, False),
          (21, 21, 21, 8, False), (21, 21, 23, 23, False), (21, 23, 23, 14, False),
          (20, 21, 21, 20, True), (20, 20, 20, 13, True), (20, 21, 21, 14, True),
          (20, 20, 21, 20, False), (20, 20, 20, 8, False), (20, 21, 21, 23, False),
          (20, 20, 20, 12, False), (21, 21, 21, 20, False), (20, 13, 13, 14, False),
          (22, 22, 22, 21, True), (22, 22, 22, 18, True), (22, 22, 22, 23, True),
          (22, 22, 22, 20, False), (22, 22, 22, 22, False), (22, 22, 17, 21, False),
          (22, 22, 22, 14, False), (22, 21, 21, 23, False),
          (18, 18, 18, 21, True), (18, 18, 18, 23, True), (18, 23, 23, 13, True),
          (18, 18, 18, 14, True), (23, 18, 18, 21, True), (18, 18, 23, 21, False),
          (18, 18, 18, 18, False), (18, 18, 18, 12, False), (18, 18, 18, 8, False),
          (18, 22, 22, 23, False), (18, 21, 21, 23, False), (18, 11, 11, 23, False),
          (16, 16, 16, 16, True), (16, 16, 16, 18, True), (16, 16, 16, 22, True),
          (16, 16, 16, 23, True), (16, 16, 16, 21, True), (16, 16, 16, 17, False),
          (16, 16, 17, 18, False), (16, 18, 18, 23, False), (16, 16, 16, 14, False),
          (17, 17, 17, 18, True), (17, 18, 18, 23, True), (18, 17, 17, 18, True),
          (17, 17, 17, 17, False), (17, 17, 17, 22, False), (17, 17, 17, 21, False),
          (17, 17, 18, 18, False), (17, 16, 16, 18, False)]
    for 처음, gate, up, down, 허용 in 혼합:
        끝 = {f"blk.3.ffn_{k}_exps.weight": v for k, v in (("gate", gate), ("up", up), ("down", down))}
        첫down = {39: 13, 21: 23, 22: 21, 18: 23, 16: 18, 17: 18}.get(처음, 처음)
        목록 = []
        for n, d, t in 공통:
            if "_exps." in n:
                t = 끝.get(n, 첫down if "down_exps" in n else 처음)
            목록.append((n, d, t))
        목록.append(("token_embd.weight", [5120, 248320], 12))
        if 허용 and gate == 1:
            # 일반 행렬과 낱말표가 전부 F16이어도 전문가 down의 Q8_0 판을 포함해야 한다.
            목록 = [(n, d, 1 if t and "_exps." not in n else t) for n, d, t in 목록]
        with open(경로, "wb") as f:
            f.write(머리텐서(정보, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"qwen35moe 전문가 {처음} → {gate} {up} {down} — {r.stderr.decode('utf8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            판 = "W8" if gate in (1, 30) or down == 30 else "K8"
            if 23 in (처음, gate, down):
                판 = "KI"
            if 39 in (처음, gate):
                판 = "MXK"
            if 처음 == 21:
                판 = "IQ3K"
            if 처음 == 20:
                판 = "IQ34K"
            if 처음 == 22:
                판 = "IQ23"
            if 18 in (처음, gate):
                판 = "IQ3XK"
            if 처음 in (16, 17) or gate == 17:
                판 = "IQ2X"
            일반 = "KI" if 판 in ("KI", "IQ3K", "IQ23", "IQ3XK", "IQ2X") else "K"
            if m["module"] != f"qwen35moe{일반}W16_5120x24x4x512x248320_MoE" + 판 or m["gen_opts"] != ["--W16", "--MoE", 판]:
                raise SystemExit(f"qwen35moe 혼합 전문가 모듈 오류 — {m}")
    # 20~23층만 남긴 Q5_K_P처럼 첫 공유 gate · up은 Q8_0, 공유 down은 K다.
    공유 = [(8, True), (12, False)]
    for up, 허용 in 공유:
        형식 = {"blk.0.ffn_gate_shexp.weight": 8, "blk.0.ffn_up_shexp.weight": up,
              "blk.0.ffn_down_shexp.weight": 13, "blk.0.ffn_gate_exps.weight": 8, "blk.0.ffn_up_exps.weight": 8}
        목록 = [(n, d, 형식.get(n, t)) for n, d, t in 공통]
        목록.append(("token_embd.weight", [5120, 248320], 12))
        with open(경로, "wb") as f:
            f.write(머리텐서(정보, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1) or (허용 and json.loads(r.stdout)["module"] != "qwen35moeKW16_5120x24x4x512x248320_MoEK8"):
            raise SystemExit(f"qwen35moe 첫 공유 Q8_0 gate · up {up} — {r.stderr.decode('utf8', 'replace')}")
    print(f"통과  qwen35moe 낱말표 {len(경우)}가지 · K_L {len(분리)}가지 · K_XL {len(큰판)}가지 · 혼합 전문가 {len(혼합)}가지 · 공유 전문가 {len(공유)}가지")
    return len(경우) + len(분리) + len(큰판) + len(혼합) + len(공유) + 큐35구간시험(서버, 자료, 정보, 공통, True)


def 젬마4낱말시험(서버, 자료):
    """12B의 윈도 층을 남긴 머리. 공유 Q8_0 표와 기존 K 표의 모듈을 구분한다."""
    메타 = [("general.architecture", "gemma4"), ("tokenizer.ggml.model", "gemma4")]
    메타 += [("gemma4." + k, v) for k, v in {
        "block_count": 1, "embedding_length": 3840, "feed_forward_length": 15360, "context_length": 262144,
        "attention.head_count": 16, "attention.head_count_kv": 8, "attention.key_length": 512,
        "attention.key_length_swa": 256, "attention.sliding_window": 1024, "attention.sliding_window_pattern": 1,
        "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4,
        "final_logit_softcapping": 30.0,
    }.items()]
    텐서 = [("output_norm.weight", [3840], 0), ("rope_freqs.weight", [256], 0)]
    for 이름, 차원, 형식 in [
        ("attn_q", [3840, 4096], 12), ("attn_k", [3840, 2048], 12), ("attn_v", [3840, 2048], 14),
        ("attn_output", [4096, 3840], 12), ("ffn_gate", [3840, 15360], 12),
        ("ffn_up", [3840, 15360], 12), ("ffn_down", [15360, 3840], 14), ("layer_output_scale", [1], 0),
    ]:
        텐서.append(("blk.0." + 이름 + ".weight", 차원, 형식))
    for 이름 in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm"):
        텐서.append(("blk.0." + 이름 + ".weight", [256 if 이름 in ("attn_q_norm", "attn_k_norm") else 3840], 0))
    경로 = os.path.join(자료, "gemma4.gguf")
    경우 = [(8, None, True), (12, None, True), (8, 12, False), (8, 8, False), (12, 8, False), (2, None, False)]
    for 낱말, 출력, 허용 in 경우:
        목록 = 텐서 + [("token_embd.weight", [3840, 262144], 낱말)]
        if 출력 is not None:
            목록.append(("output.weight", [3840, 262144], 출력))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"Gemma 4 낱말표 {낱말} · 출력 {출력} 판정 오류 — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            이름 = "gemma4K_3840x16x8x15360x262144" + ("_Q8V" if 낱말 == 8 else "")
            if m["module"] != 이름 or m["gen_opts"] != (["--Q8낱말"] if 낱말 == 8 else []):
                raise SystemExit(f"Gemma 4 낱말표 모듈 오류 — {m}")
    # Google 12B QAT는 층이 모두 Q4_0이고 출력은 K 낱말표를 공유한다.
    # 이름이 비슷한 Unsloth 파일은 처음 여섯 층의 down이 Q4_1이다.
    네비트 = [(14, None, 2, True), (12, None, 2, True), (13, None, 2, True),
          (12, None, 3, True), (14, None, 8, False), (8, None, 2, False),
          (2, None, 2, False), (23, None, 2, False), (14, 14, 2, False)]
    for 낱말, 출력, down, 허용 in 네비트:
        목록 = [(n, d, down if n.endswith("ffn_down.weight") else 2 if len(d) == 2 else f) for n, d, f in 텐서]
        목록.append(("token_embd.weight", [3840, 262144], 낱말))
        if 출력 is not None:
            목록.append(("output.weight", [3840, 262144], 출력))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 허용 else 1):
            raise SystemExit(f"Gemma 4 Q4_0 판정 오류 — {낱말}, {출력}, {down} — {r.stderr.decode('utf-8', 'replace')}")
        if 허용:
            m = json.loads(r.stdout)
            꼬리 = "_K41" if down == 3 else "_K"
            옵션 = ["--K낱말", "--Q41down"] if down == 3 else ["--K낱말"]
            if (m["module"] != "gemma4Q4_3840x16x8x15360x262144" + 꼬리 or m["gen_opts"] != 옵션
                    or m["gen"][1] != "Q4_0" or not m["exact_only"] or not m["vulkan_reason"]):
                raise SystemExit(f"Gemma 4 Q4_0 모듈 오류 — {m}")
    # Q4_1 경로는 일반 Gemma 4의 down만 대상으로 한다.
    for 잘못된 in ("attn_output", "ffn_up"):
        목록 = [(n, d, 3 if n.endswith(잘못된 + ".weight") else 2 if len(d) == 2 else f) for n, d, f in 텐서]
        목록.append(("token_embd.weight", [3840, 262144], 12))
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        if subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30).returncode != 1:
            raise SystemExit(f"Gemma 4 {잘못된}에 Q4_1을 허용함")
    print(f"통과  Gemma 4 낱말표 {len(경우)}가지 · Q4_0 {len(네비트) + 2}가지")
    return len(경우) + len(네비트) + 2


def 젬마4층입력시험(서버, 자료):
    """실수 또는 Q8_0 행렬인 E2B의 윈도 층. K 판이 없는 모듈에서 K 표나 투영을 받지 않는다."""
    메타 = [("general.architecture", "gemma4"), ("tokenizer.ggml.model", "gemma4")]
    메타 += [("gemma4." + k, v) for k, v in {
        "block_count": 1, "embedding_length": 1536, "feed_forward_length": 6144, "context_length": 131072,
        "attention.head_count": 8, "attention.head_count_kv": 1, "attention.key_length": 512,
        "attention.key_length_swa": 256, "attention.sliding_window": 512, "attention.sliding_window_pattern": 1,
        "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4,
        "embedding_length_per_layer_input": 256,
    }.items()]
    표 = [("output_norm.weight", [1536], 0), ("rope_freqs.weight", [256], 0),
         ("token_embd.weight", [1536, 262144], 30), ("per_layer_proj_norm.weight", [256], 0),
         ("per_layer_model_proj.weight", [1536, 256], 30), ("per_layer_token_embd.weight", [256, 262144], 30)]
    for 이름, 차원 in [
        ("attn_q", [1536, 2048]), ("attn_k", [1536, 256]), ("attn_v", [1536, 256]),
        ("attn_output", [2048, 1536]), ("ffn_gate", [1536, 6144]), ("ffn_up", [1536, 6144]),
        ("ffn_down", [6144, 1536]), ("inp_gate", [1536, 256]), ("proj", [256, 1536]),
    ]:
        표.append(("blk.0." + 이름 + ".weight", 차원, 30))
    for 이름 in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "post_norm", "attn_q_norm", "attn_k_norm"):
        표.append(("blk.0." + 이름 + ".weight", [256 if 이름 in ("attn_q_norm", "attn_k_norm") else 1536], 0))
    표.append(("blk.0.layer_output_scale.weight", [1], 0))
    경로 = os.path.join(자료, "gemma4-ple.gguf")
    경우 = [("per_layer_token_embd", t, t in (30, 1, 0)) for t in (30, 1, 0, 8, 14)]
    경우 += [("per_layer_model_proj", 14, False), ("blk.0.inp_gate", 12, False), ("blk.0.proj", 8, False)]
    실수행렬 = {"blk.0.inp_gate.weight", "blk.0.proj.weight"}
    양자표 = [(n, d, 0 if n in 실수행렬 else 8 if len(d) == 2 and n != "per_layer_model_proj.weight" else f)
           for n, d, f in 표]
    양자경우 = [("per_layer_token_embd", t, t == 8) for t in (8, 14, 30)]
    양자경우 += [("per_layer_model_proj", 1, True), ("per_layer_model_proj", 14, False),
               ("blk.0.inp_gate", 12, False), ("blk.0.proj", 8, False), ("blk.0.ffn_down", 30, False)]
    QAT표 = [(n, d, 14 if n in ("token_embd.weight", "per_layer_token_embd.weight")
            else 1 if n == "per_layer_model_proj.weight" else 2 if len(d) == 2 else f) for n, d, f in 표]
    QAT경우 = [("per_layer_token_embd", t, t == 14) for t in (14, 8, 30)]
    QAT경우 += [("per_layer_model_proj", 2, False), ("blk.0.inp_gate", 0, False),
              ("blk.0.proj", 8, False), ("blk.0.ffn_down", 3, False), ("token_embd", 8, False)]
    for 판, 원본, 사례, 옵션 in [
        ("W16", 표, 경우, ["--층입력"]), ("Q8", 양자표, 양자경우, ["--W16", "--층입력"]),
        ("Q4", QAT표, QAT경우, ["--K낱말", "--W16", "--층입력"]),
    ]:
        for 이름, 형식, 허용 in 사례:
            목록 = [(n, d, 형식 if n == 이름 + ".weight" else f) for n, d, f in 원본]
            with open(경로, "wb") as f:
                f.write(머리텐서(메타, 목록))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            if r.returncode != (0 if 허용 else 1):
                raise SystemExit(f"Gemma 4 {판} 층 입력 판정 오류 — {이름} {형식} — {r.stderr.decode('utf-8', 'replace')}")
            if 허용:
                m = json.loads(r.stdout)
                꼬리 = "_K_ple" if 판 == "Q4" else "_ple"
                if m["module"] != f"gemma4{판}_1536x8x1x6144x262144{꼬리}" or m["gen_opts"] != 옵션:
                    raise SystemExit(f"Gemma 4 {판} 층 입력 모듈 오류 — {m}")
        print(f"통과  Gemma 4 {판} 층 입력 {len(사례)}가지")
    return len(경우) + len(양자경우) + len(QAT경우)


def 젬마4전문가시험(서버, 자료):
    """26B-A4B의 첫 윈도 층. Q8_0과 Q4_0의 깊이 2112 · 704는 32의 배수이고 256의 배수가 아니다."""
    메타 = [("general.architecture", "gemma4"), ("tokenizer.ggml.model", "gemma4")]
    메타 += [("gemma4." + k, v) for k, v in {
        "block_count": 1, "embedding_length": 2816, "feed_forward_length": 2112, "context_length": 262144,
        "attention.head_count": 16, "attention.head_count_kv": 8, "attention.key_length": 512,
        "attention.key_length_swa": 256, "attention.sliding_window": 1024, "attention.sliding_window_pattern": 1,
        "attention.layer_norm_rms_epsilon": 1e-6, "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4,
        "final_logit_softcapping": 30.0, "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 704,
    }.items()]
    텐서 = [("output_norm.weight", [2816], 0), ("rope_freqs.weight", [256], 0), ("token_embd.weight", [2816, 262144], 8)]
    for 이름, 차원 in [
        ("attn_q", [2816, 4096]), ("attn_k", [2816, 2048]), ("attn_v", [2816, 2048]), ("attn_output", [4096, 2816]),
        ("ffn_gate", [2816, 2112]), ("ffn_up", [2816, 2112]), ("ffn_down", [2112, 2816]),
        ("ffn_gate_up_exps", [2816, 1408, 128]), ("ffn_down_exps", [704, 2816, 128]),
    ]:
        텐서.append(("blk.0." + 이름 + ".weight", 차원, 8))
    텐서 += [("blk.0.ffn_gate_inp.weight", [2816, 128], 0), ("blk.0.ffn_gate_inp.scale", [2816], 0),
           ("blk.0.ffn_down_exps.scale", [128], 0), ("blk.0.layer_output_scale.weight", [1], 0)]
    for 이름 in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm",
               "pre_ffw_norm_2", "post_ffw_norm_1", "post_ffw_norm_2"):
        텐서.append(("blk.0." + 이름 + ".weight", [256 if 이름 in ("attn_q_norm", "attn_k_norm") else 2816], 0))
    경로 = os.path.join(자료, "gemma4-moe.gguf")
    경우 = [(None, 8), ("ffn_gate_up_exps", 12), ("ffn_down_exps", 6), ("ffn_down", 6), ("ffn_gate_inp", 8)]
    for 이름, 형식 in 경우:
        목록 = [(n, d, 형식 if n == f"blk.0.{이름}.weight" else t) for n, d, t in 텐서]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 이름 is None else 1):
            raise SystemExit(f"Gemma 4 Q8_0 MoE 판정 오류 — {이름} {형식} — {r.stderr.decode('utf-8', 'replace')}")
        if 이름 is None:
            m = json.loads(r.stdout)
            if (m["module"] != "gemma4Q8_2816x16x8x2112x262144_MoEQ8" or m["gen_opts"] != ["--MoE", "Q8_0", "--W16"]
                    or (m["experts"], m["experts_used"]) != (128, 8) or not m["exact_only"]):
                raise SystemExit(f"Gemma 4 Q8_0 MoE 모듈 오류 — {m}")
    # 일반 Q8_0에서 gate/up과 down에 서로 다른 형식을 쓴다. 두 계열의 혼용은 거절한다.
    혼합 = [(21, 20, "IQ34"), (20, 8, "IQ34"), (39, 7, "MX51"),
          (21, 7, None), (39, 20, None), (39, 13, None), (20, 21, None), (8, 7, None)]
    for gu, down, 옵션 in 혼합:
        형식들 = {"blk.0.ffn_gate_up_exps.weight": gu, "blk.0.ffn_down_exps.weight": down}
        목록 = [(n, d, 형식들.get(n, t)) for n, d, t in 텐서]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 옵션 else 1):
            raise SystemExit(f"Gemma 4 혼합 MoE 판정 오류 — {gu} {down} — {r.stderr.decode('utf-8', 'replace')}")
        if 옵션:
            m = json.loads(r.stdout)
            if (m["module"] != "gemma4Q8_2816x16x8x2112x262144_MoE" + 옵션 or m["gen_opts"] != ["--MoE", 옵션, "--W16"]
                    or m["quant"] != ("IQ4_NL" if 옵션 == "IQ34" else "MXFP4_MOE") or m["gen"][1] != "Q8_0"
                    or not m["exact_only"] or not m["vulkan_reason"]):
                raise SystemExit(f"Gemma 4 혼합 MoE 모듈 오류 — {m}")
    # QAT에만 Q4_0 그룹 판을 쓴다. 전문가 한 곳만 바뀌거나 공유 표가 다르면 거절한다.
    QAT = [(n, d, 14 if n == "token_embd.weight" else 2 if t == 8 else t) for n, d, t in 텐서]
    변형 = [(None, 0), ("blk.0.ffn_gate_up_exps.weight", 8), ("blk.0.ffn_down_exps.weight", 6),
          ("blk.0.ffn_down.weight", 3), ("token_embd.weight", 8), ("blk.0.ffn_gate_inp.weight", 2)]
    for 대상, 형식 in 변형:
        목록 = [(n, d, 형식 if n == 대상 else t) for n, d, t in QAT]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 대상 is None else 1):
            raise SystemExit(f"Gemma 4 QAT MoE 판정 오류 — {대상} {형식} — {r.stderr.decode('utf-8', 'replace')}")
        if 대상 is None:
            m = json.loads(r.stdout)
            if (m["module"] != "gemma4Q4_2816x16x8x2112x262144_MoEQ4N"
                    or m["gen_opts"] != ["--MoE", "Q4_0", "--W16", "--K낱말"] or m["gen"][1] != "Q4_0"
                    or (m["experts"], m["experts_used"]) != (128, 8) or not m["exact_only"] or not m["vulkan_reason"]):
                raise SystemExit(f"Gemma 4 QAT MoE 모듈 오류 — {m}")
    # F32 라우터는 그대로 두고, 실수 전문가의 gate/up과 down은 각각 다른 형식도 받는다.
    실수 = [(30, 30, 30, 0, True), (30, 1, 0, 0, True), (1, 0, 30, 0, True), (0, 1, 1, 0, True),
          (30, 8, 30, 0, False), (30, 30, 12, 0, False), (30, 30, 30, 1, False), (8, 30, 30, 0, False)]
    for 층, gu, down, 라우터, 가능 in 실수:
        형식들 = {"blk.0.ffn_gate_up_exps.weight": gu, "blk.0.ffn_down_exps.weight": down,
               "blk.0.ffn_gate_inp.weight": 라우터}
        목록 = [(n, d, 형식들.get(n, 층 if t == 8 else t)) for n, d, t in 텐서]
        with open(경로, "wb") as f:
            f.write(머리텐서(메타, 목록))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        if r.returncode != (0 if 가능 else 1):
            raise SystemExit(f"Gemma 4 W16 MoE 판정 오류 — {층} {gu} {down} {라우터} — {r.stderr.decode('utf-8', 'replace')}")
        if 가능:
            m = json.loads(r.stdout)
            if (m["module"] != "gemma4W16_2816x16x8x2112x262144_MoEW16" or m["gen_opts"] != ["--MoE", "W16"]
                    or m["gen"][1] != "W16" or m["bf16_ok"] or not m["exact_only"] or not m["vulkan_reason"]
                    or (m["experts"], m["experts_used"]) != (128, 8)):
                raise SystemExit(f"Gemma 4 W16 MoE 모듈 오류 — {m}")
    수 = len(경우) + len(변형) + len(실수) + len(혼합)
    print(f"통과  Gemma 4 Q8_0 · 혼합 · QAT · W16 MoE {수}가지")
    return 수


def Granite시험(서버, 자료):
    """공유 낱말표, 끝 층의 형식, 일반 RoPE와 네 배율을 두 크기에서 확인한다."""
    수 = 0
    경로 = os.path.join(자료, "granite.gguf")
    for D, F in [(2048, 8192), (4096, 12800)]:
        h, V, L = D // 32, 49159, 40
        기본 = {"embedding_length": D, "feed_forward_length": F, "block_count": L, "attention.head_count": 32,
              "attention.head_count_kv": 8, "context_length": 131072, "vocab_size": V, "rope.dimension_count": h,
              "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 1e7, "embedding_scale": 12.0,
              "logit_scale": float(h // 8), "residual_scale": 0.22, "attention.scale": 1.0 / h}
        변형 = {"embedding_scale": 1.0, "logit_scale": 1.0, "residual_scale": 1.0, "attention.scale": h ** -0.5,
              "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": 16, "attention.head_count_kv": 4,
              "attention.value_length": h // 2, "attention.key_length": h // 2, "rope.dimension_count": h // 2,
              "rope.freq_base": 1e6, "rope.scaling.type": "linear", "attention.sliding_window": 512, "expert_count": 4,
              "feed_forward_length": F + 256, "vocab_size": V + 1, "context_length": 8192, "block_count": 41}
        for 경우 in ("K", "Q8_0", *변형, "배율없음", "분리", "표", "정규화", "혼합", "마지막", "잘못된폭", "전문가", "Q8혼합"):
            설정 = 기본.copy()
            if 경우 in 변형:
                설정[경우] = 변형[경우]
            if 경우 == "배율없음":
                del 설정["attention.scale"]
            메타 = [("general.architecture", "granite"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "refact")]
            메타.extend(("granite." + k, x) for k, x in 설정.items())
            t, v = (8, 8) if 경우 in ("Q8_0", "Q8혼합") else (12, 14)
            텐서 = [("token_embd.weight", [D, V], t if 경우 == "표" else v), ("output_norm.weight", [D], 0)]
            if 경우 == "분리":
                텐서.append(("output.weight", [D, V], v))
            for l in range(L):
                행렬 = [("attn_norm", [D], 0), ("ffn_norm", [D], 8 if 경우 == "정규화" else 0),
                      ("attn_q", [D, D], v if 경우 == "혼합" else t), ("attn_k", [D, 8 * h], t),
                      ("attn_v", [D, 8 * h], v if l % 2 else t), ("attn_output", [D, D], t),
                      ("ffn_gate", [D, F], t), ("ffn_up", [D, F], t), ("ffn_down", [F, D], v if l % 2 else t)]
                if l == L - 1:
                    if 경우 in ("마지막", "Q8혼합"):
                        행렬[-1] = ("ffn_down", [F, D], 14 if t == 8 else 8)
                    if 경우 == "잘못된폭":
                        행렬[-1] = ("ffn_down", [F, D // 2], v)
                    if 경우 == "전문가":
                        행렬[-1] = ("ffn_down", [F, D, 2], v)
                텐서.extend((f"blk.{l}.{이름}.weight", 모양, 형식) for 이름, 모양, 형식 in 행렬)
            with open(경로, "wb") as f:
                f.write(머리텐서(메타, 텐서))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            통과 = 경우 in ("K", "Q8_0")
            맞음 = r.returncode == (0 if 통과 else 1)
            if 맞음 and 통과:
                m = json.loads(r.stdout)
                판 = "Q8" if t == 8 else "K"
                꼬리 = "_h64" if h == 64 else ""
                맞음 = (m["arch"] == "granite" and m["module"] == f"granite{판}_{D}x32x8x{F}x{V}{꼬리}"
                      and m["gen"] == ["granite큰", 경우, str(D), "32", "8", str(F), str(V)]
                      and m["gen_opts"] == (["--헤드", "64", "--RoPE", "64"] if h == 64 else [])
                      and m["vulkan_reason"] and m["exact_only"] and not m["kv8_ok"]
                      and not m["speculative_ok"] and not m["tokenizer_reason"])
            if not 맞음:
                raise SystemExit(f"Granite 너비 {D} {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
            수 += 1
    print(f"통과  Granite 3.3 — 2B · 8B의 K · Q8_0과 잘못된 머리 {수}가지")
    return 수


def LFM3모형(n=5, k=True):
    kv = [4 if i in range(2, 24, 2) else 0 for i in range(n)]
    창 = [i in range(4, 24, 4) for i in range(n)]
    m = {"block_count": n, "embedding_length": 2048, "feed_forward_length": 7680, "attention.head_count": 16,
         "context_length": 262144, "shortconv.l_cache": 7, "attention.sliding_window": 256,
         "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4, "rope.dimension_count": 128,
         "attention.key_length": 128, "attention.value_length": 128, "attention.head_count_kv": kv,
         "attention.sliding_window_pattern": 창, "attention.layer_norm_rms_epsilon": 1e-5}
    meta = {"general.architecture": "lfm3", **{"lfm3." + key: v for key, v in m.items()}}
    t, v = (12, 14) if k else (8, 8)
    a = {"token_embd.weight": (v, (2048, 128000), 0), "output_norm.weight": (0, (2048,), 0),
         "rope_freqs.weight": (0, (64,), 0)}
    for i, h in enumerate(kv):
        b = {"attn_norm": (0, 2048), "post_attention_norm": (0, 2048), "ffn_norm": (0, 2048),
             "post_ffw_norm": (0, 2048), "ffn_down": (v, 7680, 2048), "ffn_gate": (t, 2048, 7680),
             "ffn_up": (t, 2048, 7680)}
        if h:
            b.update({"attn_gate": (t, 2048, 16), "attn_q": (t, 2048, 2048), "attn_k": (t, 2048, 512),
                      "attn_v": (v, 2048, 512), "attn_k_norm": (0, 128), "attn_q_norm": (0, 128),
                      "attn_output": (t, 2048, 2048)})
        else:
            b.update({"shortconv.conv": (0, 7, 2048), "shortconv.in_proj": (t, 2048, 6144), "shortconv.out_proj": (t, 2048, 2048)})
        for name, (q, *shape) in b.items():
            a[f"blk.{i}.{name}.weight"] = (q, tuple(shape), 0)
    return meta, a


def LFM3시험(서버, 자료):
    """LFM3 1.7B는 배열 형식과 마지막 층까지 확인한다."""
    수 = 0
    변형 = {"attention.head_count": 32, "attention.key_length": 64, "attention.value_length": 64,
          "shortconv.l_cache": 3, "attention.sliding_window": 4096, "attention.causal": 0,
          "rope.dimension_count": 64, "rope.freq_base": 1e4, "rope.freq_base_swa": 1e6,
          "vocab_size": 65536, "rope.scaling.type": "linear", "expert_count": 8,
          "attention.layer_norm_rms_epsilon": 1e-6, "feed_forward_length": 8192,
          "embedding_length": 1024, "context_length": 32768, "block_count": 25}
    텐서오류 = {"표": ("token_embd", 12, (2048, 128000)), "문": ("blk.22.attn_gate", 12, (2048, 2048)),
              "어텐션": ("blk.22.attn_v", 8, (2048, 512)), "탭": ("blk.23.shortconv.conv", 0, (3, 2048)),
              "후정규": ("blk.23.post_ffw_norm", 8, (2048,)), "주파수": ("rope_freqs", 0, (128,)),
              "출력": ("output", 14, (2048, 128000)), "Q8혼합": ("blk.23.ffn_down", 14, (7680, 2048))}
    for 경우 in ("K", "Q8_0", *변형, *텐서오류, "KV누락", "KV개수", "KV형식", "창누락", "창순서", "창형식", "마지막층"):
        meta, a = LFM3모형(24, 경우 not in ("Q8_0", "Q8혼합"))
        meta.update({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "lfm2"})
        kv = "lfm3.attention.head_count_kv"
        창 = "lfm3.attention.sliding_window_pattern"
        if 경우 == "KV개수":
            meta[kv][-1] = 4
        if 경우 != "KV형식":
            meta[kv] = tuple(meta[kv])
        if 경우 == "KV누락":
            meta[kv] = meta[kv][:-1]
        elif 경우 == "창누락":
            meta[창] = meta[창][:-1]
        elif 경우 == "창순서":
            meta[창][22] = True
        elif 경우 == "창형식":
            meta[창] = tuple(meta[창])
        elif 경우 in 변형:
            meta["lfm3." + 경우] = 변형[경우]
        elif 경우 in 텐서오류:
            key, t, dims = 텐서오류[경우]
            a[key + ".weight"] = (t, dims, 0)
        elif 경우 == "마지막층":
            del a["blk.23.shortconv.out_proj.weight"]
        경로 = os.path.join(자료, "lfm3.gguf")
        with open(경로, "wb") as f:
            f.write(머리텐서(list(meta.items()), [(name, dims, t) for name, (t, dims, _) in a.items()]))
        r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
        통과 = 경우 in ("K", "Q8_0")
        맞음 = r.returncode == (0 if 통과 else 1)
        if 통과 and 맞음:
            m = json.loads(r.stdout)
            판 = "Q8" if 경우 == "Q8_0" else "K"
            맞음 = (m["arch"] == "lfm3" and m["module"] == f"lfm3{판}_2048x16x4x7680x128000"
                  and m["gen"] == ["lfm3큰", 경우, "2048", "16", "4", "7680", "128000"]
                  and m["gen_opts"] == [] and m["vulkan_reason"] and m["exact_only"] and not m["kv8_ok"]
                  and not m["speculative_ok"] and not m["tokenizer_reason"])
        if not 맞음:
            raise SystemExit(f"LFM3 {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
        수 += 1
    print(f"통과  LFM3 — 1.7B K · Q8_0과 잘못된 머리 {수}가지")
    return 수


def GPT모형(층수=24, 혼합=False):
    """20B의 전문가 배치, 128토큰 창과 24층에서 정한 V의 형식을 재현한다."""
    값 = {"block_count": 층수, "context_length": 131072, "embedding_length": 2880,
         "feed_forward_length": 2880, "expert_count": 32, "expert_used_count": 4,
         "expert_feed_forward_length": 2880, "attention.head_count": 64,
         "attention.head_count_kv": 8, "attention.key_length": 64, "attention.value_length": 64,
         "attention.sliding_window": 128, "attention.layer_norm_rms_epsilon": 1e-5,
         "rope.freq_base": 150000.0, "rope.scaling.type": "yarn", "rope.scaling.factor": 32.0,
         "rope.scaling.original_context_length": 4096}
    meta = {"general.architecture": "gpt-oss", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "gpt-4o",
            **{"gpt-oss." + k: v for k, v in 값.items()}}
    f = 6 if 혼합 else 8
    a = {"output.weight": (8, (2880, 201088)), "output_norm.weight": (0, (2880,)),
         "token_embd.weight": (f, (2880, 201088))}
    for l in range(층수):
        p = f"blk.{l}."
        for n in ("attn_norm", "post_attention_norm"):
            a[p + n + ".weight"] = (0, (2880,))
        a[p + "attn_sinks.weight"] = (0, (64,))
        v = 8 if l < 3 or l >= 21 or l % 3 == 2 else f
        for n, t, k, z in (("q", f, 2880, 4096), ("k", f, 2880, 512), ("v", v, 2880, 512),
                           ("output", 12 if 혼합 else 8, 4096, 2880)):
            a[p + "attn_" + n + ".weight"] = (t, (k, z))
            a[p + "attn_" + n + ".bias"] = (0, (z,))
        a[p + "ffn_gate_inp.weight"] = (0, (2880, 32))
        a[p + "ffn_gate_inp.bias"] = (0, (32,))
        for n in ("gate", "up", "down"):
            a[p + "ffn_" + n + "_exps.weight"] = (39, (2880, 2880, 32))
            a[p + "ffn_" + n + "_exps.bias"] = (0, (2880, 32))
    return meta, a


def GPT시험(서버, 자료):
    변형 = {"block_count": 36, "attention.sliding_window": 127, "expert_count": 128, "expert_used_count": 8,
          "attention.layer_norm_rms_epsilon": 1e-6, "rope.scaling.factor": 8.0, "rope.scaling.type": "linear",
          "rope.scaling.original_context_length": 8192, "rope.scaling.yarn_beta_fast": 31.0}
    텐서오류 = {"attn_sinks.weight": (0, (63,)), "attn_output.bias": (0, (4096,)),
              "ffn_gate_inp.bias": (0, (4,)), "ffn_down_exps.weight": (12, (2880, 2880, 32)),
              "ffn_up_exps.bias": (0, (32, 2880)), "attn_v.weight": (6, (2880, 512))}
    수 = 0
    for 혼합 in (False, True):
        for 경우 in ("정상", *변형, *텐서오류, "누락", "혼합출력"):
            meta, a = GPT모형(24, 혼합)
            if 경우 in 변형:
                meta["gpt-oss." + 경우] = 변형[경우]
            elif 경우 in 텐서오류:
                a["blk.23." + 경우] = 텐서오류[경우]
            elif 경우 == "누락":
                del a["blk.23.ffn_gate_exps.bias"]
            elif 경우 == "혼합출력":
                a["blk.7.attn_output.weight"] = (8 if 혼합 else 12, (4096, 2880))
            경로 = os.path.join(자료, "gpt-oss.gguf")
            with open(경로, "wb") as f:
                f.write(머리텐서(meta.items(), [(n, dims, t) for n, (t, dims) in a.items()]))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            맞음 = r.returncode == (0 if 경우 == "정상" else 1)
            if 맞음 and 경우 == "정상":
                m = json.loads(r.stdout)
                맞음 = (m["arch"] == "gpt-oss" and m["quant"] == ("Q4_K_M" if 혼합 else "MXFP4_MOE")
                      and m["module"] == "gptossQ8_2880x64x8x2880x201088_h64"
                      and m["gen"] == ["gpt-oss큰", "Q8_0", "2880", "64", "8", "2880", "201088"]
                      and m["gen_opts"] == ["--헤드", "64", "--W16"] and m["experts"] == 32
                      and m["experts_used"] == 4 and m["expert_bytes"] == 10152345600
                      and m["exact_only"] and not m["kv8_ok"] and not m["speculative_ok"]
                      and m["vulkan_reason"] and not m["tokenizer_reason"])
            if not 맞음:
                raise SystemExit(f"GPT-OSS 혼합={혼합} {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
            수 += 1
    print(f"통과  GPT-OSS — 20B MXFP4 · Q4_K_M과 잘못된 머리 {수}가지")
    return 수


def Spark모형(분리):
    """X2.5의 공유 표와 X2.6의 별도 출력, 두 4B Q4_K_M의 층별 텐서."""
    설정 = {"block_count": 36, "embedding_length": 2560, "feed_forward_length": 10240,
          "context_length": 1048576, "vocab_size": 131072, "attention.head_count": 16,
          "attention.head_count_kv": 4, "attention.layer_norm_rms_epsilon": 1e-6,
          "attention.key_length": 256, "attention.value_length": 256,
          "attention.sliding_window": 512, "attention.sliding_window_pattern": [True, True, True, False] * 9,
          "rope.dimension_count": 64, "rope.freq_base": 5000000.0,
          "rope.dimension_count_swa": 256, "rope.freq_base_swa": 10000.0}
    meta = {"general.architecture": "spark2_5", "general.file_type": 15,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "spark2_5",
            "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1}
    meta.update({"spark2_5." + k: v for k, v in 설정.items()})
    a = {"token_embd.weight": (30 if 분리 else 14, (2560, 131072)), "output_norm.weight": (0, (2560,))}
    if 분리:
        a["output.weight"] = (8, (2560, 131072))
    q6 = {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31, 32, 33, 34, 35}
    for i in range(36):
        p = f"blk.{i}."
        a[p + "attn_norm.weight"] = (0, (2560,))
        a[p + "attn_qkv.weight"] = (14 if i in q6 else 12, (2560, 6144))
        a[p + "attn_gate.weight"] = (30 if 분리 else 12, (2560, 16))
        a[p + "attn_output.weight"] = (8 if 분리 else 12, (4096, 2560))
        a[p + "ffn_norm.weight"] = (0, (2560,))
        a[p + "ffn_gate.weight"] = (12, (2560, 10240))
        a[p + "ffn_up.weight"] = (12, (2560, 10240))
        a[p + "ffn_down.weight"] = (14 if i in q6 else 12, (10240, 2560))
    return meta, a


def Spark시험(서버, 자료):
    """공유 Q6_K 및 분리 BF16/Q8_0, 이동 창과 부분 회전을 검사한다."""
    수 = 0
    for 분리 in (False, True):
        변형 = {"spark2_5." + k: v for k, v in {
            "block_count": 32, "embedding_length": 4096, "feed_forward_length": 8192,
            "context_length": 4096, "vocab_size": 128000, "attention.head_count": 10,
            "attention.head_count_kv": 8, "attention.key_length": 128, "attention.value_length": 128,
            "attention.layer_norm_rms_epsilon": 1e-5, "attention.sliding_window": 1024,
            "attention.sliding_window_pattern": [True, True, True, False] * 8 + [True] * 4,
            "rope.dimension_count": 256, "rope.freq_base": 10000.0,
            "rope.dimension_count_swa": 64, "rope.freq_base_swa": 5000000.0,
            "rope.scaling.type": "linear"}.items()}
        변형.update({"general.file_type": 14, "tokenizer.ggml.pre": "qwen2",
                   "tokenizer.ggml.model": "llama", "tokenizer.ggml.bos_token_id": 1,
                   "tokenizer.ggml.eos_token_id": 0})
        잘못 = {"blk.0.attn_qkv.weight": (14, (2560, 4608)), "blk.5.attn_qkv.weight": (14, (2560, 6144)),
              "blk.3.attn_gate.weight": (12 if 분리 else 30, (2560, 16)),
              "blk.4.attn_gate.weight": (30 if 분리 else 12, (2560, 256)),
              "blk.8.attn_output.weight": (12 if 분리 else 8, (4096, 2560)),
              "blk.20.ffn_up.weight": (12, (2560, 10240, 2)), "blk.11.ffn_gate.weight": (14, (2560, 10240)),
              "blk.35.ffn_down.weight": (12, (10240, 2560)), "blk.34.ffn_norm.weight": (30, (2560,)),
              "token_embd.weight": (14 if 분리 else 30, (2560, 131072)), "output.weight": (14, (2560, 131072))}
        for 경우 in ("정상", *변형, *잘못, "누락", "잘린창", "출력반전"):
            meta, a = Spark모형(분리)
            if 경우 in 변형:
                meta[경우] = 변형[경우]
            elif 경우 in 잘못:
                a[경우] = 잘못[경우]
            elif 경우 == "누락":
                del a["blk.35.attn_gate.weight"]
            elif 경우 == "잘린창":
                meta["spark2_5.attention.sliding_window_pattern"].pop()
            elif 경우 == "출력반전":
                if 분리:
                    del a["output.weight"]
                else:
                    a["output.weight"] = (8, (2560, 131072))
            경로 = os.path.join(자료, "spark2_5.gguf")
            with open(경로, "wb") as out:
                out.write(머리텐서(meta.items(), [(n, dims, t) for n, (t, dims) in a.items()]))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            맞음 = r.returncode == (0 if 경우 == "정상" else 1)
            if 맞음 and 경우 == "정상":
                m = json.loads(r.stdout)
                suffix = "KW16" if 분리 else "K"
                opts = (["--W16"] if 분리 else []) + ["--헤드", "256", "--RoPE", "256"]
                맞음 = (m["arch"] == "spark2_5" and m["quant"] == "Q4_K_M"
                      and m["module"] == f"spark2_5{suffix}_2560x16x4x10240x131072_h256"
                      and m["gen"] == ["spark2_5큰", "K", "2560", "16", "4", "10240", "131072"]
                      and m["gen_opts"] == opts and m["layers"] == 36 and m["exact_only"] and not m["kv8_ok"]
                      and not m["speculative_ok"] and m["vulkan_reason"] and not m["tokenizer_reason"])
            if not 맞음:
                raise SystemExit(f"Spark 분리={분리} {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
            수 += 1
    print(f"통과  Spark-X2.5 · X2.6 4B — Q4_K_M과 잘못된 머리 {수}가지")
    return 수


def LFM2전문가모형(q8):
    """LiquidAI 8B-A1B의 24개 층과 Q4_K_M 또는 Q8_0 텐서 배치를 재현한다."""
    attention = (2, 6, 10, 14, 18, 21)
    kv = tuple(8 if i in attention else 0 for i in range(24))
    config = {"block_count": 24, "embedding_length": 2048, "feed_forward_length": 7168,
              "context_length": 128000, "vocab_size": 128000, "attention.head_count": 32,
              "attention.head_count_kv": kv, "attention.layer_norm_rms_epsilon": 1e-5,
              "shortconv.l_cache": 3, "rope.freq_base": 5000000.0,
              "expert_count": 32, "expert_used_count": 4, "expert_gating_func": 2,
              "expert_feed_forward_length": 1792, "leading_dense_block_count": 2}
    meta = {"general.architecture": "lfm2moe", "general.file_type": 7 if q8 else 15,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "lfm2",
            **{"lfm2moe." + k: v for k, v in config.items()}}
    f, wide = (8, 8) if q8 else (12, 14)
    tensors = {"token_embd.weight": (wide, (2048, 128000)), "token_embd_norm.weight": (0, (2048,))}
    for i in range(24):
        p = f"blk.{i}."
        for role in ("ffn", "attn"):
            tensors[p + role + "_norm.weight"] = (0, (2048,))
        if i in attention:
            for key in ("q", "k"):
                tensors[p + "attn_" + key + "_norm.weight"] = (0, (64,))
            for key in ("q", "k", "v", "output"):
                ty = wide if key == "v" and i in (10, 21) else f
                tensors[p + "attn_" + key + ".weight"] = (ty, (2048, 512 if key in ("k", "v") else 2048))
        else:
            tensors[p + "shortconv.conv.weight"] = (0, (3, 2048))
            tensors[p + "shortconv.in_proj.weight"] = (f, (2048, 6144))
            tensors[p + "shortconv.out_proj.weight"] = (f, (2048, 2048))
        if i < 2:
            for key in ("up", "gate"):
                tensors[p + "ffn_" + key + ".weight"] = (f, (2048, 7168))
            tensors[p + "ffn_down.weight"] = (wide, (7168, 2048))
        else:
            tensors[p + "ffn_gate_inp.weight"] = (0, (2048, 32))
            tensors[p + "exp_probs_b.bias"] = (0, (32,))
            for key in ("gate", "up"):
                tensors[p + "ffn_" + key + "_exps.weight"] = (f, (2048, 1792, 32))
            down = wide if i % 3 == 2 or i >= 21 else f
            tensors[p + "ffn_down_exps.weight"] = (down, (1792, 2048, 32))
    return meta, tensors


def LFM2전문가시험(서버, 자료):
    변형 = {"block_count": 23, "embedding_length": 3072, "attention.head_count": 16,
          "attention.head_count_kv": (0, 0, 8, 8) + (0,) * 20, "expert_count": 64,
          "expert_used_count": 8, "expert_gating_func": 1, "expert_weights_norm": 0,
          "expert_weights_scale": 1.25, "leading_dense_block_count": 3,
          "expert_feed_forward_length": 2048, "shortconv.l_cache": 4,
          "rope.freq_base": 1000000.0, "attention.layer_norm_rms_epsilon": 1e-6}
    수 = 0
    for q8 in (False, True):
        f, other = (8, 12) if q8 else (12, 8)
        잘못 = {"blk.2.exp_probs_b.bias": (0, (31,)), "blk.5.ffn_gate_inp.weight": (f, (2048, 32)),
              "blk.21.attn_v.weight": (other, (2048, 512)), "blk.1.ffn_up.weight": (other, (2048, 7168)),
              "blk.23.ffn_down_exps.weight": (other, (1792, 2048, 32)),
              "blk.7.ffn_gate_exps.weight": (f, (2048, 1792, 31)),
              "blk.8.ffn_up_exps.weight": (other, (2048, 1792, 32)),
              "blk.9.shortconv.conv.weight": (0, (3, 2048, 2)),
              "token_embd.weight": (other, (2048, 128000))}
        for 경우 in ("정상", *변형, *잘못, "누락", "다른형식", "출력추가"):
            meta, a = LFM2전문가모형(q8)
            if 경우 in 변형:
                meta["lfm2moe." + 경우] = 변형[경우]
            elif 경우 in 잘못:
                a[경우] = 잘못[경우]
            elif 경우 == "누락":
                del a["blk.23.exp_probs_b.bias"]
            elif 경우 == "다른형식":
                meta["general.file_type"] = 15 if q8 else 7
            elif 경우 == "출력추가":
                a["output.weight"] = a["token_embd.weight"]
            경로 = os.path.join(자료, "lfm2moe.gguf")
            with open(경로, "wb") as out:
                out.write(머리텐서(meta.items(), [(n, dims, t) for n, (t, dims) in a.items()]))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            맞음 = r.returncode == (0 if 경우 == "정상" else 1)
            if 맞음 and 경우 == "정상":
                m = json.loads(r.stdout)
                fmt, suffix, quant, size = (("Q8_0", "Q8", "Q8_0", 8235515904) if q8 else
                                             ("K", "KW16", "Q4_K_M", 4662755328))
                opts = ["--헤드", "64", "--RoPE", "64", "--MoE", fmt]
                opts = opts + ["--W16"] if q8 else ["--W16"] + opts
                name = f"lfm2moe{suffix}_2048x32x8x7168x128000_h64_MoE" + ("Q8" if q8 else "K")
                맞음 = (m["arch"] == "lfm2moe" and m["quant"] == quant and m["module"] == name
                      and m["gen"] == ["lfm2moe큰", fmt, "2048", "32", "8", "7168", "128000"]
                      and m["gen_opts"] == opts and m["experts"] == 32 and m["experts_used"] == 4
                      and m["expert_bytes"] == size and m["exact_only"] and not m["kv8_ok"]
                      and not m["speculative_ok"] and m["vulkan_reason"] and not m["tokenizer_reason"])
            if not 맞음:
                raise SystemExit(f"lfm2moe Q8={q8} {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
            수 += 1
    print(f"통과  LFM2.5 MoE 8B-A1B — Q4_K_M · Q8_0과 잘못된 머리 {수}가지")
    return 수


def LFM2시험(서버, 자료):
    """실제 층 배치와 같은 머리로 합성곱과 어텐션의 자리, 입출력 공유, 끝 층까지 검사한다."""
    수 = 0
    for L, D, F, V in [(16, 1024, 4608, 65536), (16, 1536, 6912, 65536), (16, 2048, 8192, 65536), (30, 2048, 10752, 128000)]:
        H = D // 64
        어텐션 = [2, 5, 8, 10, 12, 14] if L == 16 else [2, 5, 9, 13, 17, 21, 24, 27]
        머리 = tuple(8 if i in 어텐션 else 0 for i in range(L))
        for 경우 in ("K", "Q8_0", "층수", "스칼라", "논리배열", "잘못된KV", "다른KV", "어텐션위치", "탭", "잘못된탭",
                    "입력", "출력", "정규화", "혼합", "문", "공유", "확장", "머리", "회전", "마지막", "전문가"):
            t = 8 if 경우 == "Q8_0" else 12
            v = 8 if t == 8 else 14
            kv = {"층수": 머리[:-1], "스칼라": 8, "논리배열": [int(x > 0) for x in 머리],
                  "잘못된KV": 머리[:2] + (3,) + 머리[3:], "다른KV": 머리[:5] + (4,) + 머리[6:],
                  "어텐션위치": 머리[1:] + (0,)}.get(경우, 머리)
            설정 = {"embedding_length": D, "feed_forward_length": F, "block_count": L, "attention.head_count": H,
                  "attention.head_count_kv": kv, "context_length": 128000 if L == 16 else 131072,
                  "vocab_size": V, "shortconv.l_cache": 4 if 경우 == "탭" else 3,
                  "attention.layer_norm_rms_epsilon": 1e-5, "rope.freq_base": 1e6 if L == 16 else 1e7}
            설정.update({"확장": {"rope.scaling.type": "linear"}, "회전": {"rope.dimension_count": 32},
                       "머리": {"attention.value_length": 128}}.get(경우, {}))
            메타 = [("general.architecture", "lfm2"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "lfm2")]
            메타.extend(("lfm2." + k, x) for k, x in 설정.items())
            텐서 = [("token_embd.weight", [D, V], v), ("token_embd_norm.weight", [D], 0)]
            if 경우 == "공유":
                텐서.append(("output.weight", [D, V], v))
            for l in range(L):
                행렬 = [("attn_norm", [D], 0), ("ffn_norm", [D], 0), ("ffn_gate", [D, F], t),
                      ("ffn_up", [D, F], v if 경우 == "문" else t), ("ffn_down", [F, D], v)]
                if l in 어텐션:
                    행렬 += [("attn_q", [D, D], t), ("attn_k", [D, 512], t), ("attn_v", [D, 512], v if l == 2 else t),
                           ("attn_output", [D, D], t), ("attn_q_norm", [128 if 경우 == "정규화" else 64], 0),
                           ("attn_k_norm", [64], 0)]
                else:
                    행렬 += [("shortconv.conv", [3, D], 1 if 경우 == "잘못된탭" else 0),
                           ("shortconv.in_proj", [D, 2*D if 경우 == "입력" else 3*D], 8 if 경우 == "혼합" else t),
                           ("shortconv.out_proj", [D, D, 2] if 경우 == "전문가" else [D, F if 경우 == "출력" else D], t)]
                텐서.extend((f"blk.{l}.{이름}.weight", 모양, 형식) for 이름, 모양, 형식 in 행렬)
            if 경우 == "마지막":
                텐서.pop()
            경로 = os.path.join(자료, "lfm2.gguf")
            with open(경로, "wb") as f:
                f.write(머리텐서(메타, 텐서))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            통과 = 경우 in ("K", "Q8_0")
            맞음 = r.returncode == (0 if 통과 else 1)
            if 맞음 and 통과:
                m = json.loads(r.stdout)
                판 = "Q8" if t == 8 else "K"
                맞음 = (m["arch"] == "lfm2" and m["module"] == f"lfm2{판}_{D}x{H}x8x{F}x{V}_h64"
                      and m["gen"] == ["lfm2큰", 경우, str(D), str(H), "8", str(F), str(V)]
                      and m["gen_opts"] == ["--헤드", "64", "--RoPE", "64"] and m["vulkan_reason"]
                      and m["exact_only"] and not m["kv8_ok"] and not m["speculative_ok"] and not m["tokenizer_reason"])
            if not 맞음:
                raise SystemExit(f"LFM2 {L}층 너비 {D} {경우} 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf8', 'replace')}")
            수 += 1
    print(f"통과  LFM2 — 350M · 700M · 1.2B · 2.6B의 K · Q8_0과 잘못된 머리 {수}가지")
    return 수


def 젬마2시험(서버, 자료):
    """Gemma 2 — 실제 세 크기, 서로 다른 V · down 형식, 점수 캡과 마지막 층을 확인한다."""
    수 = 0
    for L, D, F, H, h in ((26, 2304, 9216, 8, 256), (42, 3584, 14336, 16, 256), (46, 4608, 36864, 32, 128)):
        for 경우 in ("K", "Q8_0", "배열", "점수", "출력", "윈도", "정규화", "V누락", "down", "크기", "RoPE", "머리"):
            형식 = 8 if 경우 == "Q8_0" else 12
            일부 = 8 if 형식 == 8 else 14
            설정 = {"block_count": L, "embedding_length": D, "feed_forward_length": F, "context_length": 8192,
                  "attention.head_count": H, "attention.head_count_kv": H // 2, "attention.key_length": h,
                  "attention.value_length": h, "attention.sliding_window": 4096, "attention.layer_norm_rms_epsilon": 1e-6,
                  "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0}
            설정.update({"배열": {"attention.sliding_window_pattern": [1, 0] * (L // 2)},
                       "윈도": {"attention.sliding_window_pattern": 6}, "크기": {"block_count": L - 1},
                       "점수": {"attn_logit_softcapping": 30.0}, "출력": {"final_logit_softcapping": 0.0},
                       "RoPE": {"rope.scaling.factor": 8.0}, "머리": {"attention.value_length_swa": 64}}.get(경우, {}))
            메타 = [("general.architecture", "gemma2"), ("tokenizer.ggml.model", "llama")]
            메타.extend(("gemma2." + k, v) for k, v in 설정.items())
            텐서 = [("token_embd.weight", [D, 256000], 일부), ("output_norm.weight", [D], 0)]
            for l in range(L):
                앞 = f"blk.{l}."
                for 이름, K, N, t in (("attn_q", D, H*h, 형식), ("attn_k", D, H*h//2, 형식), ("attn_v", D, H*h//2, 일부),
                                    ("attn_output", H*h, D, 형식), ("ffn_gate", D, F, 형식), ("ffn_up", D, F, 형식),
                                    ("ffn_down", F, D, 8 if 경우 == "down" and l == L-1 else 일부)):
                    if l == L-1 and 경우 == "V누락" and 이름 == "attn_v":
                        continue
                    텐서.append((앞 + 이름 + ".weight", [K, N], t))
                for 이름 in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
                    텐서.append((앞 + 이름 + ".weight", [D], 0))
            if 경우 == "정규화":
                텐서.append((앞 + "attn_q_norm.weight", [h], 0))
            경로 = os.path.join(자료, "gemma2.gguf")
            with open(경로, "wb") as f:
                f.write(머리텐서(메타, 텐서))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            통과 = 경우 in ("K", "Q8_0", "배열")
            맞음 = r.returncode == (0 if 통과 else 1)
            if 통과 and 맞음:
                m = json.loads(r.stdout)
                꼬리 = "_h128" if h == 128 else ""
                판 = "Q8" if 형식 == 8 else "K"
                맞음 = (m["module"] == f"gemma2{판}_{D}x{H}x{H//2}x{F}x256000{꼬리}" and m["exact_only"]
                      and m["gen"][:2] == ["gemma2큰", "Q8_0" if 형식 == 8 else "K"]
                      and m["gen_opts"] == (["--헤드", "128"] if 꼬리 else []) and not m["kv8_ok"] and m["vulkan_reason"])
            if not 맞음:
                raise SystemExit(f"Gemma 2 {L}층 {경우} 판정 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf-8', 'replace')}")
            수 += 1
    print(f"통과  Gemma 2 — 2B · 9B · 27B의 K · Q8_0 및 잘못된 머리 {수} 가지")
    return 수


def 젬마3혼합시험(서버, 자료):
    """GPU 없이 실제 크기의 GGUF 머리를 확인한다. 형식이 다른 마지막 층도 읽어야 한다."""
    수 = 0
    for 너비, 확장, 층수 in [(640, 2048, 18), (1152, 6912, 26)]:
        메타 = [("general.architecture", "gemma3"), ("tokenizer.ggml.model", "llama")]
        메타 += [("gemma3." + k, v) for k, v in {
            "block_count": 층수, "embedding_length": 너비, "feed_forward_length": 확장, "context_length": 32768,
            "attention.head_count": 4, "attention.head_count_kv": 1, "attention.key_length": 256, "attention.value_length": 256,
            "attention.sliding_window": 512, "attention.layer_norm_rms_epsilon": 1e-6,
        }.items()]
        for 꼴, q, o, 마지막, 통과 in [("Q4_K_M", 6, 12, 14, True), ("Q6_K", 8, 14, 14, True),
                                     ("Q8_0", 8, 8, 8, True), ("down-Q8", 6, 12, 8, False),
                                     ("down-IQ4_XS", 8, 14, 23, True), ("Q5_K_M", 7, 13, 14, True),
                                     ("IQ4_NL", 20, 13, 14, True), ("IQ4_XS", 20, 23, 13, True), ("down-IQ4_NL", 20, 23, 20, False), ("낱말-BF16", 6, 12, 14, False)]:
            텐서 = [("token_embd.weight", [너비, 262144], 30 if 꼴 == "낱말-BF16" else 8), ("output_norm.weight", [너비], 0)]
            for l in range(층수):
                앞 = f"blk.{l}."
                for 이름, K, N, f in [
                    ("attn_q", 너비, 1024, q), ("attn_k", 너비, 256, q), ("attn_v", 너비, 256, 7 if 꼴 == "IQ4_XS" else 8),
                    ("attn_output", 1024, 너비, o), ("ffn_gate", 너비, 확장, q), ("ffn_up", 너비, 확장, q),
                    ("ffn_down", 확장, 너비, 마지막 if l == 층수 - 1 else o),
                ]:
                    텐서.append((앞 + 이름 + ".weight", [K, N], f))
                for 이름 in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm"):
                    텐서.append((앞 + 이름 + ".weight", [256 if 이름 in ("attn_q_norm", "attn_k_norm") else 너비], 0))
            경로 = os.path.join(자료, "gemma3.gguf")
            with open(경로, "wb") as f:
                f.write(머리텐서(메타, 텐서))
            r = subprocess.run([서버, "--모델확인", "--머리만", 경로], capture_output=True, timeout=30)
            맞음 = r.returncode == (0 if 통과 else 1)
            if not 통과:
                이름 = "token_embd" if 꼴 == "낱말-BF16" else f"blk.{층수 - 1}.ffn_down" if 꼴.startswith("down-") else "blk.0.attn_q"
                맞음 = 맞음 and (이름 + ".weight").encode() in r.stderr and 꼴.split("-")[-1].encode() in r.stderr
            if 맞음 and 통과:
                m = json.loads(r.stdout)
                꼬리 = {"Q8_0": "", "Q5_K_M": "_K51", "IQ4_XS": "_KI", "down-IQ4_XS": "_KI"}.get(꼴, "_K")
                맞음 = (m["module"] == f"gemma3Q8_{너비}x4x1x{확장}x262144" + 꼬리
                      and m["gen_opts"] == (["--KI낱말"] if 꼬리 == "_KI" else ["--K낱말"] if 꼬리 else []) and m["gen"][1] == "Q8_0")
            if not 맞음:
                raise SystemExit(f"Gemma 3 {너비} {꼴} 판정 오류 {r.returncode} — {(r.stdout + r.stderr).decode('utf-8', 'replace')}")
            수 += 1
    print(f"통과  Gemma 3 270M · 1B — 혼합 · Q8_0 · 미지원 형식 {수} 가지")
    return 수


def 엔진시험(exe, 자료, 서버):
    """앱 · 서버를 임시 폴더(앱 + bin\\server-cuda.exe)에 두고 엔진의 길 — 서버가 뜨지 못하면 건너뜀"""
    shutil.rmtree(자료, ignore_errors=True)
    os.makedirs(os.path.join(자료, "모델"))
    앱곳 = os.path.join(자료, "앱")
    os.makedirs(os.path.join(앱곳, "bin"))
    shutil.copyfile(exe, os.path.join(앱곳, "GeulPU.exe"))
    shutil.copyfile(서버, os.path.join(앱곳, "bin", "server-cuda.exe"))
    표 = 엔진경우들()
    for i, (_, 메타, 텐서, _) in enumerate(표):
        with open(os.path.join(자료, "모델", f"e{i}.gguf"), "wb") as f:
            f.write(머리텐서(메타, 텐서))
    포트 = 빈포트()
    주소 = f"http://127.0.0.1:{포트}"
    기록 = open(os.path.join(os.path.dirname(자료.rstrip("\\/")), "모델모양_엔진앱.txt"), "ab")
    p = subprocess.Popen([os.path.join(앱곳, "GeulPU.exe"), "--포트", str(포트), "--자료", 자료, "--열지않음"], stdout=기록,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    틀림 = []
    try:
        상태 = None
        for _ in range(300):
            try:
                상태 = json.loads(urllib.request.urlopen(주소 + "/api/state", timeout=10).read())
                break
            except Exception:
                if p.poll() is not None:
                    break
                time.sleep(0.1)
        if 상태 is None:
            raise SystemExit(f"앱이 뜨지 않았다(종료 코드 {p.poll()})")
        엔진 = 상태.get("engine")
        if not 엔진:
            print("모델 모양(엔진): 건너뜀 — 서버(--구조들)가 뜨지 못했다(GPU 드라이버가 없는 기기)")
            return
        이름들 = [x.get("name") for x in 엔진.get("archs", [])]
        혼합수 = 엑사큰시험(서버, 자료) + 엑사시험(서버, 자료) + 파이4미니시험(서버, 자료) + 파이3시험(서버, 자료) + 큐2혼합시험(서버, 자료) + 표준최소시험(서버, 자료) + 젬마4전문가시험(서버, 자료) + 젬마4층입력시험(서버, 자료) + 젬마4낱말시험(서버, 자료) + 젬마2시험(서버, 자료) + LFM2시험(서버, 자료) + LFM2전문가시험(서버, 자료) + LFM3시험(서버, 자료) + Spark시험(서버, 자료) + Granite시험(서버, 자료) + GPT시험(서버, 자료) + 젬마3혼합시험(서버, 자료) + 큐35출력시험(서버, 자료) + 큐3전문가시험(서버, 자료)
        q3 = next((x for x in 엔진.get("archs", []) if x.get("name") == "qwen3moe"), {})
        맞음 = "qwen2" in 이름들 and "qwen35" in 이름들 and "gemma2" in 이름들 and "lfm2" in 이름들 and "lfm2moe" in 이름들 and "lfm3" in 이름들 and "spark2_5" in 이름들 and "granite" in 이름들 and "gpt-oss" in 이름들 and q3.get("moe") and q3.get("exact_only")
        print(f"{'통과' if 맞음 else '틀림'}  engine.archs — {이름들}", flush=True)
        if not 맞음:
            틀림.append("engine.archs")
        칸 = {os.path.basename(m["path"]): m for m in 상태["models"]}
        for i, (이름, _, _, 기대) in enumerate(표):
            s = (칸.get(f"e{i}.gguf") or {}).get("shape") or {}
            까닭 = s.get("reason") or ""
            맞음 = s.get("ok") is False and 까닭.startswith(기대)
            print(f"{'통과' if 맞음 else '틀림'}  {이름} — {까닭[:70]}", flush=True)
            if not 맞음:
                틀림.append(이름)
    finally:
        p.terminate()
        p.wait(30)
    print(f"모델 모양(엔진): 모두 통과 ({len(표) + 1 + 혼합수} 가지)" if not 틀림 else f"모델 모양(엔진): 틀림 {len(틀림)} — {'; '.join(틀림)}")
    sys.exit(1 if 틀림 else 0)


def 빈포트():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    exe, 자료 = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    if "--엔진" in sys.argv:
        엔진시험(exe, 자료, os.path.abspath(sys.argv[sys.argv.index("--엔진") + 1]))
        return
    shutil.rmtree(자료, ignore_errors=True)
    os.makedirs(os.path.join(자료, "모델"))
    표 = 경우들()
    for i, (_, 메타, _) in enumerate(표):
        with open(os.path.join(자료, "모델", f"m{i}.gguf"), "wb") as f:
            f.write(머리(메타))
    포트 = 빈포트()
    주소 = f"http://127.0.0.1:{포트}"
    기록 = open(os.path.join(os.path.dirname(자료.rstrip("\\/")), "모델모양_앱.txt"), "ab")
    p = subprocess.Popen([exe, "--포트", str(포트), "--자료", 자료, "--열지않음"], stdout=기록, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL)
    틀림 = []
    try:
        상태 = None
        for _ in range(300):
            try:
                상태 = json.loads(urllib.request.urlopen(주소 + "/api/state", timeout=10).read())
                break
            except Exception:
                if p.poll() is not None:
                    break
                time.sleep(0.1)
        if 상태 is None:
            raise SystemExit(f"앱이 뜨지 않았다(종료 코드 {p.poll()})")
        칸 = {os.path.basename(m["path"]): m for m in 상태["models"]}
        for i, (이름, _, 기대) in enumerate(표):
            s = (칸.get(f"m{i}.gguf") or {}).get("shape") or {}
            까닭 = s.get("reason") or ""
            맞음 = s.get("ok") is False and 까닭.startswith(기대)
            print(f"{'통과' if 맞음 else '틀림'}  {이름} — {까닭[:70]}", flush=True)
            if not 맞음:
                틀림.append(이름)
    finally:
        p.terminate()
        p.wait(30)
    print(f"모델 모양: 모두 통과 ({len(표)} 가지)" if not 틀림 else f"모델 모양: 틀림 {len(틀림)} — {'; '.join(틀림)}")
    sys.exit(1 if 틀림 else 0)


if __name__ == "__main__":
    main()
