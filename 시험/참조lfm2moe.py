"""LFM2.5-8B-A1B의 실파일 두 형식에 대한 독립 정밀 참조.

공개 설정과 구현의 라우터를 기준으로 한다.
https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/blob/main/config.json
https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm2_moe/modeling_lfm2_moe.py
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "계약")]
import gguf읽기 as G  # noqa: E402
import 정수계약 as C  # noqa: E402
import 참조lfm2 as L  # noqa: E402
import 참조7B as R  # noqa: E402


def 설정(g):
    m = g.meta
    if m.get("general.architecture") != "lfm2moe":
        raise ValueError("lfm2moe가 아니다")
    값 = {"embedding_length": 2048, "attention.head_count": 32, "vocab_size": 128000,
         "feed_forward_length": 7168, "block_count": 24, "context_length": 128000,
         "rope.freq_base": 5000000, "expert_count": 32, "expert_used_count": 4,
         "leading_dense_block_count": 2, "expert_feed_forward_length": 1792,
         "expert_gating_func": 2, "shortconv.l_cache": 3}
    for k, v in 값.items():
        if m.get("lfm2moe." + k) != v:
            raise ValueError(k)
    eps = m.get("lfm2moe.attention.layer_norm_rms_epsilon")
    if eps is None or np.float32(eps) != np.float32(1e-5):
        raise ValueError("epsilon")
    kv = tuple(8 if i in (2, 6, 10, 14, 18, 21) else 0 for i in range(24))
    heads = m.get("lfm2moe.attention.head_count_kv")
    if not isinstance(heads, (list, tuple)) or tuple(heads) != kv:
        raise ValueError("KV 머리 수")
    for k, v in (("attention.key_length", 64), ("attention.value_length", 64),
                 ("rope.dimension_count", 64), ("rope.scaling.type", "none"),
                 ("expert_weights_norm", True), ("expert_weights_scale", 1.0)):
        if m.get("lfm2moe." + k, v) != v:
            raise ValueError(k)
    t = g.tensors
    if len(t) != 256 or "token_embd.weight" not in t:
        raise ValueError("낱말표 또는 텐서 수")
    q8 = t["token_embd.weight"][0] == G.Q8_0
    if m.get("general.file_type") != (7 if q8 else 15):
        raise ValueError("파일 형식과 낱말표의 조합")
    q4, q6 = (G.Q8_0, G.Q8_0) if q8 else (G.Q4_K, G.Q6_K)

    def check(name, kind, *dims):
        item = t.get(name)
        if item is None or item[0] != kind or tuple(item[1]) != dims:
            raise ValueError(name)

    check("token_embd.weight", q6, 2048, 128000)
    check("token_embd_norm.weight", G.F32, 2048)
    for i, k in enumerate(kv):
        p = f"blk.{i}."
        check(p + "attn_norm.weight", G.F32, 2048)
        check(p + "ffn_norm.weight", G.F32, 2048)
        if k:
            for suffix in ("q", "k"):
                check(p + "attn_" + suffix + "_norm.weight", G.F32, 64)
            check(p + "attn_q.weight", q4, 2048, 2048)
            check(p + "attn_k.weight", q4, 2048, 512)
            check(p + "attn_v.weight", q6 if i in (10, 21) else q4, 2048, 512)
            check(p + "attn_output.weight", q4, 2048, 2048)
        else:
            check(p + "shortconv.conv.weight", G.F32, 3, 2048)
            check(p + "shortconv.in_proj.weight", q4, 2048, 6144)
            check(p + "shortconv.out_proj.weight", q4, 2048, 2048)
        if i < 2:
            for suffix in ("gate", "up"):
                check(p + "ffn_" + suffix + ".weight", q4, 2048, 7168)
            check(p + "ffn_down.weight", q6, 7168, 2048)
        else:
            check(p + "ffn_gate_inp.weight", G.F32, 2048, 32)
            check(p + "exp_probs_b.bias", G.F32, 32)
            for suffix in ("gate", "up"):
                check(p + "ffn_" + suffix + "_exps.weight", q4, 2048, 1792, 32)
            down = q6 if i in (2, 5, 8, 11, 14, 17, 20, 21, 22, 23) else q4
            check(p + "ffn_down_exps.weight", down, 1792, 2048, 32)
    return kv, np.float32(eps), 값["rope.freq_base"]


def 라우팅(점수, 치우침):
    """보정 점수로 네 전문가를 고르고 원래 시그모이드 값으로 비중을 정한다."""
    if np.ndim(점수) != 2 or np.shape(점수)[1] != 32 or np.shape(치우침) != (32,):
        raise ValueError("32개 전문가의 점수와 치우침이 필요하다")
    확률 = C.시그모이드(점수)
    번호 = C.상위k(C.더(확률, 치우침[None, :]), 4)
    선택 = np.take_along_axis(확률, 번호, axis=1)
    분모 = 선택[:, 0]
    for i in range(1, 4):
        분모 = C.더(분모, 선택[:, i])
    분모 = C.더(분모, np.float32(1e-6))
    return 번호, C.나눔(선택, 분모[:, None])


def 전문가(g, p, h):
    점수 = R.곱(h, R.가중(g, p + "ffn_gate_inp.weight"), np.zeros(32, np.float32))
    번호, 비중 = 라우팅(점수, g.풀기(p + "exp_probs_b.bias"))
    return R.선택전문가(g, p, h, 번호, 비중)


def 앞으로(g, 경우, 말=True):
    return L.혼합층(g, 경우, 설정(g), 말, 일반층=2, 전문가=전문가)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for 이름 in ("gguf", "폴더", "출력"):
        ap.add_argument(이름, type=Path)
    raise SystemExit(0 if L.엔진대조(**vars(ap.parse_args()), 계산=앞으로) else 1)
