"""LFM3 1.7B GGUF의 독립 정밀 참조. 합성곱과 어텐션 상태는 요청마다 분리한다."""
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


def 합성곱(입력, 탭, 상태=None):
    """왼쪽에 과거 여섯 행을 둔다. 기준 탭은 가장 오래된 행부터 읽는다."""
    b, c, x = np.split(np.asarray(입력, f32), 3, axis=1)
    n, d = x.shape
    w = np.asarray(탭, f32)
    if 상태 is None:
        상태 = np.zeros((6, d), f32)
    if n == 0 or w.shape != (d, 7) or np.shape(상태) != (6, d):
        raise ValueError("일곱 탭과 과거 여섯 행이 필요하다")
    y = np.concatenate([np.asarray(상태, f32), C.곱(b, x)])
    s = C.곱(w[:, 0], y[:n])
    for j in range(1, 7):
        s = C.fma32(np.broadcast_to(w[:, j], (n, d)).copy(), y[j:j + n], s)
    return C.곱(c, s), y[-6:].copy()


def 머리문(어텐션, 문):
    n = len(어텐션)
    if 어텐션.shape != (n, 2048) or 문.shape != (n, 16):
        raise ValueError("어텐션 16개 머리마다 스칼라 하나를 받는다")
    return C.곱(어텐션.reshape(n, 16, 128), C.시그모이드(문)[:, :, None]).reshape(n, 2048)


def 설정(g):
    """LFM3 1.7B의 일반 대화용 24층과, 시험에 쓸 앞부분을 확인한다."""
    m = g.meta
    n = m.get("lfm3.block_count", 0)
    if type(n) is not int or not 1 <= n <= 24 or m.get("general.architecture") != "lfm3":
        raise ValueError("일반 LFM3 1.7B의 1~24층만 받는다")
    kv = [4 if i >= 2 and i % 2 == 0 else 0 for i in range(n)]
    창 = [i in (4, 8, 12, 16, 20) for i in range(n)]
    설정값 = {"embedding_length": 2048, "feed_forward_length": 7680, "attention.head_count": 16,
           "context_length": 262144, "shortconv.l_cache": 7, "attention.sliding_window": 256,
           "rope.freq_base": 1e6, "rope.freq_base_swa": 1e4, "rope.dimension_count": 128,
           "attention.key_length": 128, "attention.value_length": 128}
    for k, 값 in 설정값.items():
        if m.get("lfm3." + k) != 값:
            raise ValueError(k)
    for k, 값 in (("attention.head_count_kv", kv), ("attention.sliding_window_pattern", 창)):
        a = m.get("lfm3." + k)
        if not isinstance(a, (list, tuple)) or list(a) != 값 or any(type(v) is not type(값[0]) for v in a):
            raise ValueError(k)
    if (f32(m.get("lfm3.attention.layer_norm_rms_epsilon", 0)) != f32(1e-5)
            or m.get("lfm3.attention.causal", True) is not True or m.get("lfm3.vocab_size", 128000) != 128000
            or any(k.startswith(("lfm3.rope.scaling.", "lfm3.expert")) for k in m)):
        raise ValueError("인과 어텐션과 고정된 두 RoPE 표를 쓰는 일반 모델만 받는다")
    남은 = set(g.tensors)

    def 검사(name, dims, *형식):
        key = name + ".weight"
        if key not in 남은:
            raise ValueError(key)
        남은.remove(key)
        t, shape, _ = g.tensors[key]
        if t not in 형식 or tuple(shape) != dims:
            raise ValueError(key)
        return t

    낱말 = 검사("token_embd", (2048, 128000), GR.Q6_K, GR.Q8_0)
    주 = GR.Q8_0 if 낱말 == GR.Q8_0 else GR.Q4_K
    검사("output_norm", (2048,), GR.F32)
    검사("rope_freqs", (64,), GR.F32)
    for i, 머리 in enumerate(kv):
        p = f"blk.{i}."
        for name in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            검사(p + name, (2048,), GR.F32)
        for name in ("ffn_gate", "ffn_up"):
            검사(p + name, (2048, 7680), 주)
        검사(p + "ffn_down", (7680, 2048), 주, 낱말)
        if 머리:
            검사(p + "attn_gate", (2048, 16), 주)
            for a in ("q", "k"):
                검사(p + "attn_" + a + "_norm", (128,), GR.F32)
            검사(p + "attn_q", (2048, 2048), 주)
            검사(p + "attn_k", (2048, 512), 주)
            검사(p + "attn_v", (2048, 512), 주, 낱말)
            검사(p + "attn_output", (2048, 2048), 주)
        else:
            검사(p + "shortconv.conv", (7, 2048), GR.F32)
            검사(p + "shortconv.in_proj", (2048, 6144), 주)
            검사(p + "shortconv.out_proj", (2048, 2048), 주)
    if 남은:
        raise ValueError("예상 밖의 텐서 " + min(남은))
    return kv, 창


def 위치표(g, 길이):
    인자 = g.풀기("rope_freqs.weight")
    if 인자.shape != (64,) or not np.isfinite(인자).all() or not (인자 > 0).all():
        raise ValueError("전체 어텐션의 RoPE 인자는 유한한 양수여야 한다")
    return (C.rope표(길이, 1e6, hd=128, 인자=인자), C.rope표(길이, 1e4, hd=128))


def 어텐션(q, k, v, 표, 이동):
    """QK 정규화를 마친 머리에 RoPE를 적용한다. GQA는 4 대 1이고 창에는 현재 위치를 포함한다."""
    pos = np.arange(len(q))
    kh = [C.rope(x, *표, pos) for x in np.split(k, 4, axis=1)]
    vh = np.split(v, 4, axis=1)
    return np.concatenate([C.어텐션(C.rope(x, *표, pos), kh[i // 4], vh[i // 4], 창=256 if 이동 else None)
                           for i, x in enumerate(np.split(q, 16, axis=1))], 1)


def 앞으로(g, 경우, 말=True):
    kv, 창 = 설정(g)
    if not 경우 or any(not 1 <= len(ids) <= 262144 for ids in 경우):
        raise ValueError("문맥 길이 범위를 벗어난 요청이다")
    시작 = np.cumsum([0] + [len(ids) for ids in 경우])
    표 = 위치표(g, max(64, max(map(len, 경우))))
    x = R35.임베딩(g, 경우)
    eps = f32(1e-5)
    for l, k in enumerate(kv):
        t = time.monotonic()
        p = f"blk.{l}."

        def proj(h, name):
            name = p + name + ".weight"
            return R7.곱(h, R7.가중(g, name), np.zeros(g.tensors[name][1][1], f32))

        def norm(h, name):
            return C.rms정규화(h, g.풀기(p + name + ".weight"), eps)

        h = norm(x, "attn_norm")
        if k:
            q, key, v = (proj(h, "attn_" + a) for a in "qkv")
            q = C.머리정규화(q, g.풀기(p + "attn_q_norm.weight"), eps, 128)
            key = C.머리정규화(key, g.풀기(p + "attn_k_norm.weight"), eps, 128)
            y = [어텐션(q[a:b], key[a:b], v[a:b], 표[창[l]], 창[l]) for a, b in zip(시작, 시작[1:])]
            z = proj(머리문(np.concatenate(y), proj(h, "attn_gate")), "attn_output")
        else:
            u = proj(h, "shortconv.in_proj")
            w = g.풀기(p + "shortconv.conv.weight")
            y = [합성곱(u[a:b], w)[0] for a, b in zip(시작, 시작[1:])]
            z = proj(np.concatenate(y), "shortconv.out_proj")
        x = C.더(x, norm(z, "post_attention_norm"))
        h = norm(x, "ffn_norm")
        y = proj(C.swiglu(proj(h, "ffn_gate"), proj(h, "ffn_up")), "ffn_down")
        x = C.더(x, norm(y, "post_ffw_norm"))
        if 말:
            print(f"층 {l}: {time.monotonic() - t:.1f} 초", flush=True)
    h = C.rms정규화(x, g.풀기("output_norm.weight"), eps)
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
