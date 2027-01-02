"""EXAONE 4.0 1.2B · 32B의 층별 어텐션과 후정규화 CPU 참조."""
import math

import numpy as np

import gguf읽기 as GR
import 정수계약 as C


def 회전창(m, 층):
    """1.2B는 전 층 회전, 32B는 이동 창 층만 회전한다."""
    패턴 = m.get("exaone4.attention.sliding_window_pattern")
    if 패턴 is None:
        return True, None
    return (True, m["exaone4.attention.sliding_window"]) if 패턴[층] else (False, None)


def 검사(g):
    """공식 4.0 두 크기의 머리와 텐서를 검사한다. 4.5의 추가 예측 층은 제외한다."""
    m = g.meta
    층 = m.get("exaone4.block_count", 0)
    큰 = m.get("exaone4.embedding_length") == 5120
    폭, 확장, 길이, 머리, 칸 = (5120, 27392, 131072, 40, 128) if 큰 else (2048, 4096, 65536, 32, 64)
    규격 = {
        "embedding_length": 폭, "feed_forward_length": 확장, "context_length": 길이,
        "attention.head_count": 머리, "attention.head_count_kv": 8,
        "attention.key_length": 칸, "attention.value_length": 칸, "rope.freq_base": 1e6,
        "vocab_size": 102400,
    }
    if (m.get("general.architecture") != "exaone4" or not 1 <= 층 <= (64 if 큰 else 30) or
            any(m.get("exaone4." + k) != v for k, v in 규격.items()) or
            not math.isclose(m.get("exaone4.attention.layer_norm_rms_epsilon", 0), 1e-5, rel_tol=1e-5)):
        raise ValueError("EXAONE 4.0의 기본 치수가 다르다")
    if (m.get("exaone4.rope.dimension_count", 칸) != 칸 or "exaone4.nextn_predict_layers" in m or
            any(k.startswith("exaone4.rope.scaling.") for k in m) or "exaone4.rope.freq_base_swa" in m):
        raise ValueError("추가 예측 층 없이 헤드 전체의 rope_freqs만 받는다")
    창 = m.get("exaone4.attention.sliding_window", 0)
    패턴 = m.get("exaone4.attention.sliding_window_pattern")
    if 큰:
        if (창 != 4096 or not isinstance(패턴, list) or len(패턴) != 층 or
                any(v is not (i % 4 != 3) for i, v in enumerate(패턴))):
            raise ValueError("32B는 창 4096의 세 층과 전체 어텐션 한 층을 반복한다")
    elif 창 or any(k.startswith("exaone4.attention.sliding_window_pattern") for k in m):
        raise ValueError("1.2B는 전체 어텐션만 받는다")
    if len(g.tensors) != (4 if 큰 else 3) + 11 * 층:
        raise ValueError("출력 구성이 다르거나 한 층의 행렬 7개와 정규화 4개가 빠졌다")

    def 확인(이름, 모양, 형식=(GR.F32,)):
        t, dims, _ = g.tensors.get(이름, (None, None, None))
        if t not in 형식 or dims != 모양:
            raise ValueError(f"{이름}: 잘못된 형식 {t} 또는 모양 {dims}")
        return t

    if 큰:
        표 = 확인("token_embd.weight", (폭, 102400), (GR.Q8_0, GR.Q4_K, GR.Q5_K, GR.Q6_K, GR.IQ4_XS))
        확인("output.weight", (폭, 102400), (GR.Q8_0,) if 표 == GR.Q8_0 else (GR.Q6_K,))
        행렬 = (표,)
        값 = (GR.Q5_K,) if 표 == GR.IQ4_XS else (표, GR.Q6_K) if 표 in (GR.Q4_K, GR.Q5_K) else 행렬
        내림 = (GR.IQ4_XS, GR.Q5_K) if 표 == GR.IQ4_XS else 값
    else:
        표 = 확인("token_embd.weight", (폭, 102400), (GR.Q8_0, GR.Q6_K, GR.BF16))
        행렬 = (GR.IQ4_XS, GR.Q4_K, GR.Q5_K, GR.Q6_K) if 표 == GR.Q6_K else (표,)
        값 = 내림 = 행렬
    확인("output_norm.weight", (폭,))
    확인("rope_freqs.weight", (칸 // 2,))
    인자 = g.풀기("rope_freqs.weight")
    if not (np.isfinite(인자) & (인자 >= 1) & (인자 <= 16)).all():
        raise ValueError("EXAONE 4.0의 주파수 인자 범위를 벗어났다")
    for i in range(층):
        p = f"blk.{i}."
        for k in ("post_attention_norm", "post_ffw_norm"):
            확인(p + k + ".weight", (폭,))
        for k in ("attn_q_norm", "attn_k_norm"):
            확인(p + k + ".weight", (칸,))
        for k in ("attn_q", "attn_output"):
            확인(p + k + ".weight", (폭, 폭), 행렬)
        확인(p + "attn_k.weight", (폭, 8 * 칸), 행렬)
        확인(p + "attn_v.weight", (폭, 8 * 칸), 값)
        for k in ("ffn_gate", "ffn_up"):
            확인(p + k + ".weight", (폭, 확장), 행렬)
        확인(p + "ffn_down.weight", (확장, 폭), 내림)
    return 인자


def 후잔차(x, 투영, 무게, eps):
    """출력 투영을 정규화한 뒤 원래 잔차를 한 번 더한다."""
    return (x + C.rms정규화(투영, 무게, eps)).astype(np.float32)
