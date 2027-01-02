"""GPT-OSS 20B의 정밀 모드 CPU 참조. 기기 코드와 독립적으로 GGUF 텐서와 각 행을 읽는다."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "계약")]
import gguf읽기 as GR      # noqa: E402
import 정수계약 as C       # noqa: E402
import 참조7B as R7        # noqa: E402
import 참조35 as R35       # noqa: E402

f32 = np.float32


def 설정(g):
    m = g.meta
    n = m.get("gpt-oss.block_count")
    if m.get("general.architecture") != "gpt-oss" or not isinstance(n, int) or not 1 <= n <= 24:
        raise ValueError("GPT-OSS 20B가 아니다")
    spec = {
        "context_length": 131072, "embedding_length": 2880, "feed_forward_length": 2880,
        "expert_feed_forward_length": 2880, "expert_count": 32, "expert_used_count": 4,
        "attention.head_count": 64, "attention.head_count_kv": 8, "attention.sliding_window": 128,
        "attention.key_length": 64, "attention.value_length": 64, "rope.freq_base": 150000,
        "rope.scaling.type": "yarn", "rope.scaling.factor": 32, "rope.scaling.original_context_length": 4096,
    }
    defaults = {"rope.scaling.yarn_beta_fast": 32, "rope.scaling.yarn_beta_slow": 1,
                "rope.dimension_count": 64, "vocab_size": 201088, "attention.causal": True}
    if (any(m.get("gpt-oss." + k) != v for k, v in spec.items()) or
            any(m.get("gpt-oss." + k, v) != v for k, v in defaults.items()) or
            f32(m.get("gpt-oss.attention.layer_norm_rms_epsilon", 0)) != f32(1e-5)):
        raise ValueError("GPT-OSS 20B의 치수, 정규화, 창 또는 YaRN 설정이 다르다")
    if len(g.tensors) != 3 + 19 * n:
        raise ValueError("텐서 개수가 맞지 않다")

    def 검사(name, kind, *dims):
        if name not in g.tensors or g.tensors[name][0] != kind or tuple(g.tensors[name][1]) != dims:
            raise ValueError(f"{name} 텐서가 없거나 모양 또는 형식이 다르다")

    base = g.tensors.get("token_embd.weight", (None,))[0]
    if base not in (GR.Q5_0, GR.Q8_0):
        raise ValueError("Q5_0 또는 Q8_0 낱말표가 필요하다")
    검사("token_embd.weight", base, 2880, 201088)
    검사("output.weight", GR.Q8_0, 2880, 201088)
    검사("output_norm.weight", GR.F32, 2880)
    for i in range(n):
        p = f"blk.{i}."
        검사(p + "attn_norm.weight", GR.F32, 2880)
        검사(p + "post_attention_norm.weight", GR.F32, 2880)
        검사(p + "attn_sinks.weight", GR.F32, 64)
        for proj, width in (("q", 4096), ("k", 512), ("v", 512), ("output", 2880)):
            kind = base
            if proj == "output" and base == GR.Q5_0:
                kind = GR.Q4_K
            if proj == "v" and (i < 3 or i >= 21 or i % 3 == 2):
                kind = GR.Q8_0
            검사(p + "attn_" + proj + ".weight", kind, 4096 if proj == "output" else 2880, width)
            검사(p + "attn_" + proj + ".bias", GR.F32, width)
        검사(p + "ffn_gate_inp.weight", GR.F32, 2880, 32)
        검사(p + "ffn_gate_inp.bias", GR.F32, 32)
        for w in ("gate", "up", "down"):
            검사(p + "ffn_" + w + "_exps.weight", GR.MXFP4, 2880, 2880, 32)
            검사(p + "ffn_" + w + "_exps.bias", GR.F32, 2880, 32)
    return n


def 고르기(로짓):
    """작은 번호부터 동점을 풀고 고른 네 점수에만 소프트맥스를 적용한다."""
    번호 = C.상위k(로짓, 4)
    return 번호, C.소프트맥스전문가(np.take_along_axis(로짓, 번호, -1))


def 문(gate, up):
    """치우침은 행렬곱에 포함한다. gate에는 하한이 없다."""
    g = np.minimum(gate, f32(7))
    u = np.clip(up, f32(-7), f32(7))
    a = C.곱(g, C.시그모이드(C.곱(g, f32(1.702))))
    return C.곱(a, C.더(u, f32(1)))


def 전문가(g, p, h):
    점수 = R7.곱(h, R7.가중(g, p + "ffn_gate_inp.weight"), g.풀기(p + "ffn_gate_inp.bias"))
    번호, 비중 = 고르기(점수)
    y = np.zeros((4,) + h.shape, f32)
    bias = {name: g.풀기(p + "ffn_" + name + "_exps.bias") for name in ("gate", "up", "down")}

    def 곱(x, name, e):
        return R7.곱(x, R7.가중전문가(g, p + "ffn_" + name + "_exps.weight", e), bias[name][e])

    for e in np.unique(번호):
        행, 순위 = np.nonzero(번호 == e)
        x = np.ascontiguousarray(h[행])
        y[순위, 행] = 곱(문(곱(x, "gate", e), 곱(x, "up", e)), "down", e)
    return C.전문가합(비중, y)


def 어텐션(q, k, v, 표, 싱크, 층):
    """GGUF에 저장된 반쪽 쌍을 그대로 회전한다. 창은 0번 층부터 번갈아 적용한다."""
    pos = np.arange(len(q))
    keys = [C.rope(x, *표, pos) for x in np.split(k, 8, axis=1)]
    values = np.split(v, 8, axis=1)
    out = []
    for i, head in enumerate(np.split(q, 64, axis=1)):
        sink = np.full(len(q), 싱크[i], f32)
        out.append(C.어텐션(C.rope(head, *표, pos), keys[i // 8], values[i // 8],
                           창=128 if 층 % 2 == 0 else None, 싱크=sink))
    return np.concatenate(out, axis=1)


def 앞으로(g, 경우, 말=True):
    n = 설정(g)
    if not 경우 or any(not 1 <= len(x) <= 131072 for x in 경우):
        raise ValueError("비어 있거나 문맥보다 긴 입력이다")
    시작 = np.cumsum([0] + [len(x) for x in 경우])
    표 = C.rope표(max(64, max(map(len, 경우))), 150000, hd=64, 얀=(32, 4096))
    x = R35.임베딩(g, 경우)
    for i in range(n):
        t = time.monotonic()
        p = f"blk.{i}."

        def 투영(a, name):
            key = p + "attn_" + name
            return R7.곱(a, R7.가중(g, key + ".weight"), g.풀기(key + ".bias"))

        h = C.rms정규화(x, g.풀기(p + "attn_norm.weight"), f32(1e-5))
        q, k, v = (투영(h, name) for name in "qkv")
        싱크 = g.풀기(p + "attn_sinks.weight")
        y = [어텐션(q[a:b], k[a:b], v[a:b], 표, 싱크, i) for a, b in zip(시작, 시작[1:])]
        x = C.더(x, 투영(np.concatenate(y), "output"))
        h = C.rms정규화(x, g.풀기(p + "post_attention_norm.weight"), f32(1e-5))
        x = C.더(x, 전문가(g, p, h))
        if 말:
            print(f"층 {i}: {time.monotonic() - t:.1f} 초", flush=True)
    h = C.rms정규화(x, g.풀기("output_norm.weight"), f32(1e-5))
    return R35.출력곱(g, h), 시작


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
