"""Granite 3.3 Instruct의 정밀 참조. 네 배율은 IBM의 두 공식 GGUF에 맞춘다."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "계약")]
import gguf읽기 as GR       # noqa: E402
import 정수계약 as C        # noqa: E402
import 참조7B as R7         # noqa: E402
import 참조35 as R35        # noqa: E402

f32 = np.float32


def 설정(g):
    """Granite 3.3 Instruct 두 크기에서 공유 낱말표와 배율, 매 층의 형식을 함께 검사한다."""
    m = g.meta
    d = m.get("granite.embedding_length")
    if m.get("general.architecture") != "granite" or d not in (2048, 4096):
        raise ValueError("Granite 3.3 2B · 8B가 아니다")
    hd = d // 32
    f = 8192 if hd == 64 else 12800
    n = m.get("granite.block_count")
    if not isinstance(n, int) or not 1 <= n <= 40:
        raise ValueError("Granite 층 수가 맞지 않다")
    spec = {
        "vocab_size": 49159, "feed_forward_length": f, "context_length": 131072,
        "attention.head_count": 32, "attention.head_count_kv": 8, "rope.dimension_count": hd,
        "rope.freq_base": 10000000, "attention.scale": 1 / hd, "embedding_scale": 12,
        "logit_scale": hd // 8,
    }
    if (any(m.get("granite." + k) != v for k, v in spec.items()) or
            m.get("granite.attention.key_length", hd) != hd or m.get("granite.attention.value_length", hd) != hd or
            f32(m.get("granite.residual_scale", 0)) != f32(0.22) or
            f32(m.get("granite.attention.layer_norm_rms_epsilon", 0)) != f32(1e-5) or
            any(k.startswith(("granite.rope.scaling.", "granite.expert", "granite.attention.sliding")) for k in m)):
        raise ValueError("Granite 치수, 배율, RoPE 또는 창 설정이 다르다")
    if len(g.tensors) != 2 + 9 * n:
        raise ValueError("치우침 없이 낱말표를 공유해야 한다")

    def 검사(name, dims, types):
        if name not in g.tensors:
            raise ValueError(f"{name} 텐서가 없다")
        t, shape, _ = g.tensors[name]
        if tuple(shape) != dims or t not in types:
            raise ValueError(f"{name}의 모양 또는 형식이 맞지 않다")
        return t

    emb = 검사("token_embd.weight", (d, 49159), (GR.Q8_0, GR.Q6_K))
    검사("output_norm.weight", (d,), (GR.F32,))
    일반 = (GR.Q8_0,) if emb == GR.Q8_0 else (GR.Q4_K,)
    혼합 = 일반 if emb == GR.Q8_0 else (GR.Q4_K, GR.Q6_K)
    for i in range(n):
        p = f"blk.{i}."
        for norm in ("attn_norm", "ffn_norm"):
            검사(p + norm + ".weight", (d,), (GR.F32,))
        for key, size in (("attn_q", d), ("attn_k", 8 * hd), ("attn_v", 8 * hd),
                          ("attn_output", d), ("ffn_gate", f), ("ffn_up", f)):
            검사(p + key + ".weight", (d, size), 혼합 if key == "attn_v" else 일반)
        검사(p + "ffn_down.weight", (f, d), 혼합)
    return n, hd


def 잔차(x, y):
    """배율 곱의 반올림을 보존한다. 덧셈과 한 연산으로 합치지 않는다."""
    return C.더(x, C.곱(y, f32(0.22)))


def 어텐션(q, k, v, 표, hd):
    """점수의 합에 1/hd를 곱한다. GQA 머리 넷이 KV 머리 하나를 참조한다."""
    pos = np.arange(len(q))

    def heads(a):
        return np.split(a, a.shape[1] // hd, axis=1)

    def 회전(x):
        # GGUF의 (a0,b0,a1,b1,...)를 (a0,a1,...,b0,b1,...)로 바꾸고 RoPE를 적용한다.
        return C.rope(np.concatenate((x[:, ::2], x[:, 1::2]), axis=1), *표, pos)

    kh = [회전(x) for x in heads(k)]
    vh = heads(v)
    return np.concatenate([C.어텐션(회전(x), kh[i // 4], vh[i // 4], 눈금=f32(1 / hd))
                           for i, x in enumerate(heads(q))], axis=1)


def 앞으로(g, 경우, 말=True):
    n, hd = 설정(g)
    if not 경우 or any(len(x) == 0 or len(x) > 131072 for x in 경우):
        raise ValueError("비어 있거나 문맥보다 긴 입력이다")
    시작 = np.cumsum([0] + [len(ids) for ids in 경우])
    표 = C.rope표(max(64, max(map(len, 경우))), 1e7, hd=hd)
    x = C.곱(R35.임베딩(g, 경우), f32(12))
    for l in range(n):
        t = time.monotonic()
        p = f"blk.{l}."

        def proj(h, name):
            name = p + name + ".weight"
            return R7.곱(h, R7.가중(g, name), np.zeros(g.tensors[name][1][1], f32))

        h = C.rms정규화(x, g.풀기(p + "attn_norm.weight"), f32(1e-5))
        q, key, v = (proj(h, "attn_" + a) for a in "qkv")
        y = [어텐션(q[a:b], key[a:b], v[a:b], 표, hd) for a, b in zip(시작, 시작[1:])]
        x = 잔차(x, proj(np.concatenate(y), "attn_output"))
        h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), f32(1e-5))
        x = 잔차(x, proj(C.swiglu(proj(h, "ffn_gate"), proj(h, "ffn_up")), "ffn_down"))
        if 말:
            print(f"층 {l}: {time.monotonic() - t:.1f} 초", flush=True)
    h = C.rms정규화(x, g.풀기("output_norm.weight"), f32(1e-5))
    return C.곱(R35.출력곱(g, h), f32(8 / hd)), 시작


def 엔진대조(gguf, 폴더, 출력):
    g = GR.GGUF(str(gguf))
    경우 = []
    while (p := 폴더 / f"경우{len(경우)}_토큰.bin").is_file():
        경우.append(np.fromfile(p, np.int64))
    t = time.monotonic()
    logits, 시작 = 앞으로(g, 경우)
    결과 = {"gguf": gguf.name, "모드": "정밀", "경우": []}
    for i, (a, b) in enumerate(zip(시작, 시작[1:])):
        r = logits[a:b]
        y = np.fromfile(폴더 / f"경우{i}_로짓.bin", f32).reshape(r.shape)
        결과["경우"].append({"토큰": len(r), "다른 칸": R7.다른칸(y, r), "칸": int(r.size),
                             "행마다 다른 칸": [R7.다른칸(u, v) for u, v in zip(y, r)]})
    결과["CPU 참조 초"] = round(time.monotonic() - t, 1)
    결과["모두 0"] = all(x["다른 칸"] == 0 for x in 결과["경우"])
    출력.write_text(json.dumps(결과, ensure_ascii=False, indent=1), encoding="utf8")
    return 결과["모두 0"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for 이름 in ("gguf", "폴더", "출력"):
        ap.add_argument(이름, type=Path)
    raise SystemExit(0 if 엔진대조(**vars(ap.parse_args())) else 1)
