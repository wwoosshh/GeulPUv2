#!/usr/bin/env python3
"""Gemma 4 26B-A4B의 W16 · IQ34 · MX51 전문가 경로를 시험하는 두 층 GGUF를 만든다.

python -I -X utf8 시험/합성gemma4.py 출력.gguf
커널생성 gemma4큰 W16 256 4 2 512 4096 출력.gl --MoE W16

--MoE IQ34 또는 --MoE MX51을 붙이면 일반 행렬은 Q8_0을 쓴다.
커널생성 gemma4큰 Q8_0 256 4 2 512 4096 출력.gl --MoE IQ34 --W16

첫 층은 윈도 어텐션, 둘째는 k와 v를 공유하는 전체 어텐션이다.
전문가 폭 704는 원본과 같고, gate/up과 down의 원소 바이트 수를 섞는다.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import GGUF쓰기 as W


def 합성(전문가="W16"):
    if 전문가 not in ("W16", "IQ34", "MX51"):
        raise ValueError(전문가)
    일반 = 30 if 전문가 == "W16" else 8
    gu, down = {"W16": ((30, 0), (1, 30)), "IQ34": ((21, 20), (20, 8)),
                "MX51": ((39, 13), (7, 8))}[전문가]
    D, H, V, F, E, A = 256, 4, 4096, 512, 8, 704
    keys = [("general.architecture", 8, "gemma4"), ("general.name", 8, f"gemma4-{전문가.lower()}-test"),
            ("tokenizer.ggml.model", 8, "gemma4"), ("gemma4.attention.head_count_kv", 9, (4, [2, 1])),
            ("gemma4.attention.sliding_window_pattern", 9, (7, [1, 0]))]
    for k, v in {
        "block_count": 2, "context_length": 4096, "embedding_length": D, "feed_forward_length": F,
        "expert_count": E, "expert_used_count": 2, "expert_feed_forward_length": A,
        "attention.head_count": H, "attention.key_length": 512, "attention.key_length_swa": 256,
        "attention.sliding_window": 16, "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4, "final_logit_softcapping": 30.0,
    }.items():
        keys.append(("gemma4." + k, 4 if isinstance(v, int) else 6, v))
    tensors = []
    rng = np.random.default_rng(26)

    def put(name, shape, t=0):
        if t in (7, 8, 13, 20, 21, 39):
            칸, 바이트 = {7: (32, 24), 8: (32, 34), 13: (256, 176), 20: (32, 18),
                       21: (256, 110), 39: (32, 17)}[t]
            assert shape[-1] % 칸 == 0
            raw = rng.integers(0, 256, (*shape[:-1], shape[-1] // 칸, 바이트), dtype=np.uint8)
            if t == 39:
                raw[..., 0] = rng.integers(119, 123, raw.shape[:-1], dtype=np.uint8)
            else:
                d = {7: 0.004, 8: 0.00045, 13: 0.00004, 20: 0.0006, 21: 0.0002}[t]
                raw[..., :2] = np.array([d], "<f2").view(np.uint8)
                if t in (7, 13):
                    raw[..., 2:4] = np.array([-0.06 if t == 7 else 0.0006], "<f2").view(np.uint8)
            tensors.append((name, shape[::-1], t, raw.tobytes()))
            return
        if len(shape) == 1:
            x = np.ones(shape, "<f4")
        else:
            x = rng.standard_normal(shape, dtype=np.float32) / np.float32(shape[-1] ** 0.5)
        if t == 30:
            x = (x.view("<u4") >> 16).astype("<u2")
        elif t == 1:
            x = x.astype("<f2")
        tensors.append((name, shape[::-1], t, x.tobytes()))

    put("token_embd.weight", (V, D), 일반)
    put("output_norm.weight", (D,))
    put("rope_freqs.weight", (256,))
    for l, hd in enumerate((256, 512)):
        p = f"blk.{l}."
        for n in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm",
                  "pre_ffw_norm_2", "post_ffw_norm_1", "post_ffw_norm_2"):
            put(p + n + ".weight", (D,))
        for n in ("attn_q_norm", "attn_k_norm"):
            put(p + n + ".weight", (hd,))
        put(p + "attn_q.weight", (H * hd, D), 일반)
        put(p + "attn_k.weight", (512, D), 일반)
        if l == 0:
            put(p + "attn_v.weight", (512, D), 일반)
        put(p + "attn_output.weight", (D, H * hd), 일반)
        put(p + "ffn_gate.weight", (F, D), 일반)
        put(p + "ffn_up.weight", (F, D), 일반)
        put(p + "ffn_down.weight", (D, F), 일반)
        put(p + "ffn_gate_inp.weight", (E, D))
        put(p + "ffn_gate_inp.scale", (D,))
        put(p + "ffn_down_exps.scale", (E,))
        put(p + "ffn_gate_up_exps.weight", (E, 2 * A, D), gu[l])
        put(p + "ffn_down_exps.weight", (E, D, A), down[l])
        put(p + "layer_output_scale.weight", (1,))
    return W.짓기(keys, tensors, 32)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("출력", type=Path)
    parser.add_argument("--MoE", choices=("W16", "IQ34", "MX51"), default="W16")
    args = parser.parse_args()
    args.출력.write_bytes(합성(args.MoE))
