"""일반 LFM2 GGUF의 독립 정밀 참조. 합성곱과 어텐션 상태는 요청마다 분리한다."""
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
    """일반 텍스트 파일의 층 배치는 KV 머리 배열을 따른다. 0은 짧은 합성곱이다."""
    m = g.meta
    if m.get("general.architecture") != "lfm2":
        raise ValueError("lfm2 구조만 받는다")
    d, f, h, v, n = (m["lfm2." + key] for key in
                     ("embedding_length", "feed_forward_length", "attention.head_count", "vocab_size", "block_count"))
    kv = m["lfm2.attention.head_count_kv"]
    if (not isinstance(kv, (list, tuple)) or len(kv) != n or n < 1 or d != 64 * h or
            min(d, f, v) < 1 or any(k < 0 or (k and h % k) for k in kv) or m["lfm2.shortconv.l_cache"] != 3):
        raise ValueError("LFM2의 층별 KV 머리 수, 헤드 크기 또는 합성곱 폭이 맞지 않는다")
    eps, theta = m["lfm2.attention.layer_norm_rms_epsilon"], m["lfm2.rope.freq_base"]
    if not (0 < eps < 1 and 0 < theta < np.inf) or m.get("lfm2.rope.dimension_count", 64) != 64:
        raise ValueError("LFM2 RMS 또는 RoPE 설정을 확인한다")
    used = set()

    def check(name, shape, types=(GR.Q4_K, GR.Q5_K, GR.Q6_K, GR.Q8_0)):
        t, dims, _ = g.tensors.get(name, (None, (), None))
        if tuple(dims) != shape or t not in types or shape[0] % GR.블록[t][0]:
            raise ValueError(f"{name} 형식 {t}, 모양 {dims} (기대 {shape})")
        used.add(name)

    check("token_embd.weight", (d, v))
    check("token_embd_norm.weight", (d,), (GR.F32,))
    for l, k in enumerate(kv):
        p = f"blk.{l}."
        for stem in ("attn", "ffn"):
            check(p + stem + "_norm.weight", (d,), (GR.F32,))
        check(p + "ffn_gate.weight", (d, f))
        check(p + "ffn_up.weight", (d, f))
        check(p + "ffn_down.weight", (f, d))
        if k:
            for stem in ("q", "k"):
                check(p + f"attn_{stem}_norm.weight", (64,), (GR.F32,))
            for stem in ("q", "k", "v", "output"):
                check(p + f"attn_{stem}.weight", (d, 64 * k if stem in ("k", "v") else d))
        else:
            check(p + "shortconv.conv.weight", (3, d), (GR.F32,))
            check(p + "shortconv.in_proj.weight", (d, 3 * d))
            check(p + "shortconv.out_proj.weight", (d, d))
    if g.tensors.keys() - used:
        raise ValueError(f"지원하지 않는 텐서 {sorted(g.tensors.keys() - used)}")
    return kv, eps, theta


def 합성곱(입력, 탭, 상태=None):
    """[B, C, x] → C · conv(B · x). 상태는 지난 두 행의 B · x이고, 첫 탭이 가장 오래된 행이다."""
    b, c, x = np.split(np.asarray(입력, f32), 3, axis=1)
    n, d = x.shape
    w = np.asarray(탭, f32)
    if 상태 is None:
        상태 = np.zeros((2, d), f32)
    if w.shape != (d, 3) or np.shape(상태) != (2, d):
        raise ValueError("합성곱 탭 또는 이력의 모양이 맞지 않는다")
    y = np.concatenate([np.asarray(상태, f32), C.곱(b, x)])
    s = C.곱(w[:, 0], y[:n])
    for j in (1, 2):
        s = C.fma32(np.broadcast_to(w[:, j], (n, d)).copy(), y[j:j + n], s)
    return C.곱(c, s), y[-2:].copy()


def 어텐션(q, k, v, 표):
    """한 요청. 머리 정규화를 마친 Q와 K에 RoPE를 적용하고 KV 머리를 공유한다."""
    pos = np.arange(len(q))
    def heads(a):
        return np.split(a, a.shape[1] // 64, axis=1)
    kh = [C.rope(x, *표, pos) for x in heads(k)]
    vh = heads(v)
    group = q.shape[1] // k.shape[1]
    return np.concatenate([C.어텐션(C.rope(x, *표, pos), kh[i // group], vh[i // group], 눈금=f32(0.125))
                           for i, x in enumerate(heads(q))], 1)


def 앞으로(g, 경우, 말=True):
    return 혼합층(g, 경우, 설정(g), 말)


def 혼합층(g, 경우, 구성, 말=True, *, 일반층=None, 전문가=None):
    """합성곱과 어텐션을 공유한다. 일반 FFN이 끝난 뒤에만 전문가를 사용한다."""
    kv, eps, theta = 구성
    if 일반층 is None:
        일반층 = len(kv)
    if not 0 <= 일반층 <= len(kv) or (일반층 < len(kv) and 전문가 is None):
        raise ValueError("일반층 수 또는 전문가 계산이 맞지 않는다")
    if not 경우 or any(not len(ids) for ids in 경우):
        raise ValueError("각 요청에 한 토큰 이상이 있어야 한다")
    시작 = np.cumsum([0] + [len(ids) for ids in 경우])
    표 = C.rope표(max(64, max(map(len, 경우))), theta, hd=64)
    x = R35.임베딩(g, 경우)
    for l, k in enumerate(kv):
        t = time.monotonic()
        p = f"blk.{l}."

        def proj(h, name):
            name = p + name + ".weight"
            return R7.곱(h, R7.가중(g, name), np.zeros(g.tensors[name][1][1], f32))

        h = C.rms정규화(x, g.풀기(p + "attn_norm.weight"), eps)
        if k:
            q, key, v = (proj(h, "attn_" + a) for a in "qkv")
            q = C.머리정규화(q, g.풀기(p + "attn_q_norm.weight"), eps, 64)
            key = C.머리정규화(key, g.풀기(p + "attn_k_norm.weight"), eps, 64)
            y = [어텐션(q[a:b], key[a:b], v[a:b], 표) for a, b in zip(시작, 시작[1:])]
            x = C.더(x, proj(np.concatenate(y), "attn_output"))
        else:
            u = proj(h, "shortconv.in_proj")
            w = g.풀기(p + "shortconv.conv.weight")
            y = [합성곱(u[a:b], w)[0] for a, b in zip(시작, 시작[1:])]
            x = C.더(x, proj(np.concatenate(y), "shortconv.out_proj"))
        h = C.rms정규화(x, g.풀기(p + "ffn_norm.weight"), eps)
        if l < 일반층:
            ffn = proj(C.swiglu(proj(h, "ffn_gate"), proj(h, "ffn_up")), "ffn_down")
        else:
            ffn = 전문가(g, p, h)
        x = C.더(x, ffn)
        if 말:
            print(f"층 {l}({'어텐션' if k else '합성곱'}): {time.monotonic() - t:.1f} 초", flush=True)
    h = C.rms정규화(x, g.풀기("token_embd_norm.weight"), eps)
    return R35.출력곱(g, h), 시작


def 엔진대조(gguf, 폴더, 출력, 계산=앞으로):
    g = GR.GGUF(str(gguf))
    경우 = []
    while (p := 폴더 / f"경우{len(경우)}_토큰.bin").is_file():
        경우.append(np.fromfile(p, np.int64))
    t = time.monotonic()
    logits, 시작 = 계산(g, 경우)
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
