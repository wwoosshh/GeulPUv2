"""Spark-X2.5 · X2.6 4B Q4_K_M의 GGUF 배치와 정밀 계산 순서.

https://huggingface.co/XHToken/Spark-X2.5-4B/blob/607bb1f124c3fa3377fdb01a636ef1b76acf7e00/modeling_spark.py
https://huggingface.co/XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/config.json
두 설정의 낱말표 공유 여부와 달리 X2.6 GGUF에는 output.weight가 있다.
FFN은 GeulPU 계약의 tanh 근사 GeGLU로 계산한다.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "계약")]
import gguf읽기 as G  # noqa: E402
import 정수계약 as C  # noqa: E402
import 참조35 as R35  # noqa: E402
import 참조7B as R  # noqa: E402
from 참조lfm2 import 엔진대조  # noqa: E402


def 설정(g):
    m = g.meta

    def 확인(key, val):
        actual = m.get(key)
        if type(actual) is not type(val) or actual != val:
            raise ValueError(key)

    확인("general.architecture", "spark2_5")
    확인("general.file_type", 15)
    for k, v in {
        "block_count": 36, "embedding_length": 2560, "feed_forward_length": 10240,
        "context_length": 1048576, "vocab_size": 131072, "attention.head_count": 16,
        "attention.head_count_kv": 4, "attention.key_length": 256, "attention.value_length": 256,
        "attention.sliding_window": 512, "rope.dimension_count": 64, "rope.dimension_count_swa": 256,
        "rope.freq_base": 5000000.0, "rope.freq_base_swa": 10000.0,
        "attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
    }.items():
        확인("spark2_5." + k, v)
    창 = m.get("spark2_5.attention.sliding_window_pattern")
    if 창 != [True, True, True, False] * 9 or not all(type(v) is bool for v in 창):
        raise ValueError("attention.sliding_window_pattern")
    for k, v in (("model", "gpt2"), ("pre", "spark2_5"), ("bos_token_id", 0), ("eos_token_id", 1)):
        확인("tokenizer.ggml." + k, v)
    분리 = 'output.weight' in g.tensors
    기대 = {}

    def 행렬(key, 형식, *차원):
        기대[key + ".weight"] = (형식, tuple(차원))

    행렬("output_norm", G.F32, 2560)
    행렬("token_embd", G.BF16 if 분리 else G.Q6_K, 2560, 131072)
    if 분리:
        행렬("output", G.Q8_0, 2560, 131072)
    for l in range(36):
        p = f"blk.{l}."
        f = G.Q6_K if l < 4 or l % 3 == 0 or l >= 30 else G.Q4_K
        행렬(p + "attn_norm", G.F32, 2560)
        행렬(p + "ffn_norm", G.F32, 2560)
        행렬(p + "attn_qkv", f, 2560, 6144)
        행렬(p + "attn_gate", G.BF16 if 분리 else G.Q4_K, 2560, 16)
        행렬(p + "attn_output", G.Q8_0 if 분리 else G.Q4_K, 4096, 2560)
        행렬(p + "ffn_gate", G.Q4_K, 2560, 10240)
        행렬(p + "ffn_up", G.Q4_K, 2560, 10240)
        행렬(p + "ffn_down", f, 10240, 2560)
    if set(기대) != set(g.tensors):
        raise ValueError("Spark-X 4B의 텐서 목록이 다르다")
    for k, v in 기대.items():
        a, b, _ = g.tensors[k]
        if v != (a, tuple(b)):
            raise ValueError((k, v, (a, b)))
    return "X2.6" if 분리 else "X2.5"


def 머리묶음(qkv, 점수, 창씀):
    if qkv.ndim != 2 or not len(qkv) or qkv.shape[1] != 6144 or 점수.shape != (len(qkv), 16):
        raise ValueError("QKV 또는 머리 게이트 크기")
    n = len(qkv)
    폭, 밑, 창 = (256, 10000, 512) if 창씀 else (64, 5000000, None)
    cos, sin = C.rope표(n, 밑, hd=폭)

    def 머리(x):
        p = C.rope(x[:, :폭], cos, sin, np.arange(n))
        return np.concatenate((p, x[:, 폭:]), 1) if 폭 < 256 else p

    q, k, v = np.split(qkv, [4096, 5120], axis=1)
    qs = [머리(x) for x in np.split(q, 16, axis=1)]
    ks = [머리(x) for x in np.split(k, 4, axis=1)]
    vs = [np.ascontiguousarray(x) for x in np.split(v, 4, axis=1)]
    out = []
    for h in range(16):
        y = C.어텐션(qs[h], ks[h // 4], vs[h // 4], 눈금=np.float32(1 / 16), 창=창)
        out.append(C.게이트(y, np.broadcast_to(점수[:, h:h + 1], y.shape).copy()))
    return np.concatenate(out, 1)


def 앞으로(g, 경우, 말=True):
    설정(g)
    if not 경우 or any(not len(ids) for ids in 경우):
        raise ValueError("각 요청에 토큰이 필요하다")
    시작 = np.cumsum([0] + [len(ids) for ids in 경우])
    eps = g.meta["spark2_5.attention.layer_norm_rms_epsilon"]
    x = R35.임베딩(g, 경우)
    for l, 창씀 in enumerate(g.meta["spark2_5.attention.sliding_window_pattern"]):
        t = time.monotonic()
        p = f"blk.{l}."

        def proj(h, 이름):
            key = p + 이름 + ".weight"
            return R.곱(h, R.가중(g, key), np.zeros(g.tensors[key][1][1], np.float32))

        h = C.rms정규화(x, g.풀기(p + "attn_norm.weight"), eps)
        qkv = proj(h, "attn_qkv")
        gates = proj(h, "attn_gate")
        y = [머리묶음(qkv[a:b], gates[a:b], 창씀) for a, b in zip(시작, 시작[1:])]
        x = C.더(x, proj(np.concatenate(y), "attn_output"))
        h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), eps)
        f = C.겔루(proj(h, "ffn_gate"), proj(h, "ffn_up"))
        x = C.더(x, proj(f, "ffn_down"))
        if 말:
            print(f"층 {l}({'창' if 창씀 else '전체'}): {time.monotonic() - t:.1f} 초", flush=True)
    h = C.rms정규화(x, g.풀기("output_norm.weight"), eps)
    return R35.출력곱(g, h), 시작


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for 이름 in ("gguf", "폴더", "출력"):
        ap.add_argument(이름, type=Path)
    raise SystemExit(0 if 엔진대조(**vars(ap.parse_args()), 계산=앞으로) else 1)
