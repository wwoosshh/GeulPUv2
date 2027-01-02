"""Phi-3 Mini 4K · Phi-3.5 Mini · Phi-4 · Phi-4 Mini의 합친 투영을 정수 계약의 행 단위로 읽는다."""
import copy
import math

import gguf읽기 as GR


def 구간(텐서, 이름, 폭, 분할):
    """GGUF의 ne0가 한 행의 깊이다. 블록을 풀기 전에 행 경계로 자른다."""
    형식, 모양, 시작 = 텐서[이름]
    if 형식 not in (GR.Q8_0, GR.Q4_0, GR.Q4_1, GR.Q2_K, GR.Q3_K, GR.IQ3_S, GR.IQ3_XXS, GR.IQ2_S, GR.IQ2_XS, GR.IQ2_XXS, GR.IQ4_NL, GR.Q4_K, GR.Q5_K, GR.Q6_K, GR.IQ4_XS, GR.F16, GR.BF16):
        raise ValueError(f"{이름}: 형식 {형식}")
    단위, 바이트 = GR.블록[형식]
    if 모양 != (폭, sum(n for _, n in 분할)) or 폭 % 단위 or any(n <= 0 for _, n in 분할):
        raise ValueError(f"{이름}: 모양 {모양}")
    행 = 폭 // 단위 * 바이트
    for 대상, 길이 in 분할:
        if 대상 != 이름 and 대상 in 텐서:
            raise ValueError(f"{대상}: 분리 행렬이 이미 있다")
        텐서[대상] = 형식, (폭, 길이), 시작
        시작 += 행 * 길이


def 긴로프(g, 문맥):
    """현재 입력 길이와 무관하게 서버의 설정 문맥을 사용한다."""
    m = g.meta
    if m["phi3.context_length"] != 131072:
        return None, None
    if 문맥 is None or not 1 <= 문맥 <= 131072:
        raise ValueError("Mini LongRoPE의 설정 문맥을 지정해야 한다")
    짝 = []
    for 이름 in ("rope_factors_short.weight", "rope_factors_long.weight"):
        if 이름 not in g.tensors or g.tensors[이름][:2] != (GR.F32, (48,)):
            raise ValueError("LongRoPE는 F32 48칸 두 벌이 필요하다")
        인자 = g.풀기(이름)
        if not all(1.0 <= f <= 128.0 for f in 인자):
            raise ValueError("Mini의 LongRoPE 인자 범위를 벗어났다")
        짝.append(인자)
    return 짝[문맥 > 4096], m["phi3.rope.scaling.attn_factor"]


def 미니층(표, q, o, 위, 아래):
    if 표 == GR.Q8_0:
        if q == GR.Q2_K:
            return o == 아래 == GR.Q3_K and 위 == q
        if q == GR.Q4_K:
            return o == 아래 == GR.Q5_K and 위 == GR.Q3_K
        if q == GR.Q5_K:
            return o == 위 == GR.Q4_K and 아래 in (GR.Q4_K, GR.Q6_K)
        if q == GR.Q6_K:
            return o == 위 and o in (GR.Q5_K, q) and 아래 in (o, q)
    if 표 in (GR.Q8_0, GR.BF16):
        return q == o == 위 == 아래 == 표
    if 표 == GR.Q5_K:
        return o == GR.IQ3_S and 위 == q and (
            (q == GR.IQ3_XXS and 아래 == q) or (q == GR.IQ2_S and 아래 in (q, o)))
    if 표 != GR.Q6_K:
        return False
    if q == GR.Q2_K:
        return o == 아래 == GR.Q3_K and 위 == q
    if q == GR.Q3_K:
        return o == 위 == 아래 == q
    if q == GR.Q4_K and o == GR.Q5_K and 위 == GR.Q3_K:
        return 아래 == o
    if q == GR.Q4_0:
        return o == 위 == q and 아래 in (q, GR.Q4_1)
    if q in (GR.IQ4_NL, GR.Q4_1):
        return o == 위 == 아래 == q
    if q == GR.IQ3_S:
        return o == 아래 == q and 위 in (q, GR.IQ3_XXS)
    if q == o == GR.Q4_K and 위 in (GR.Q3_K, GR.IQ3_S):
        return 아래 in (q, GR.Q5_K if 위 == GR.Q3_K else 위)
    return all(t in (GR.Q4_K, GR.Q5_K, GR.Q6_K, GR.IQ4_XS) for t in (q, o, 위, 아래))


def 분리(g):
    """원래 GGUF의 사전과 데이터는 바꾸지 않는다. 점수 눈금과 RoPE는 실제 헤드 폭을 따른다."""
    m = g.meta
    if m["general.architecture"] != "phi3":
        raise ValueError("phi3 구조가 필요하다")
    def 값(키):
        return m["phi3." + 키]
    d, f = 값("embedding_length"), 값("feed_forward_length")
    h, kv = 값("attention.head_count"), 값("attention.head_count_kv")
    층, 길이 = 값("block_count"), 값("context_length")
    넷미니 = (d, f, h, kv, 길이) == (3072, 8192, 24, 8, 131072)
    if not 넷미니 and (d, f, h, kv, 길이) not in ((3072, 8192, 32, 32, 4096), (3072, 8192, 32, 32, 131072), (5120, 17920, 40, 10, 16384)):
        raise ValueError("Mini 4K · LongRoPE 128K 또는 Phi-4 기본 구조만 받는다")
    if not 1 <= 층 <= (32 if 넷미니 else h) or not math.isclose(값("attention.layer_norm_rms_epsilon"), 1e-5, rel_tol=1e-5):
        raise ValueError("잘못된 층수 또는 RMSNorm eps")
    hd = d // h
    if (any(m.get("phi3." + key, hd) != hd for key in ("attention.key_length", "attention.value_length")) or
            m.get("phi3.rope.dimension_count", hd) != (96 if 넷미니 else hd)):
        raise ValueError("다른 헤드 폭 또는 회전 차원")
    if 넷미니:
        표, 모양, _ = g.tensors.get("token_embd.weight", (None, None, None))
        if "output.weight" in g.tensors or 모양 != (3072, 200064):
            raise ValueError("Phi-4 Mini는 공유 낱말표가 필요하다")
        첫형식 = g.tensors.get("blk.0.attn_qkv.weight", (None,))[0]
        for i in range(층):
            투영 = [g.tensors.get(f"blk.{i}.{이름}.weight", (None,))[0]
                  for 이름 in ("attn_qkv", "attn_output", "ffn_up", "ffn_down")]
            if 투영[0] != 첫형식 or not 미니층(표, *투영):
                raise ValueError("공유 낱말표와 투영 형식이 다르다")
        if 첫형식 == GR.Q4_0 and not any(g.tensors[f"blk.{i}.ffn_down.weight"][0] == GR.Q4_1 for i in range(층)):
            raise ValueError("Q4_0 층과 공유 Q6_K 표는 Q4_1 down 혼합만 받는다")
    elif any(t == GR.BF16 for t, _, _ in g.tensors.values()):
        raise ValueError("BF16은 Phi-4 Mini의 공유 출력에서만 받는다")
    긴 = 길이 == 131072
    창 = m.get("phi3.attention.sliding_window", 0)
    if (m.get("phi3.rope.scaling.type", "none") != "none" or "phi3.rope.scaling.factor" in m or
            (창 not in (0, 길이) and not (긴 and 창 > 길이))):
        raise ValueError("다른 RoPE 늘이기와 이동 창은 받지 않는다")
    if 긴:
        if (m.get("phi3.rope.scaling.original_context_length") != 4096 or m.get("phi3.rope.freq_base") != 10000 or
                m.get("phi3.rope.scaling.attn_factor") != 1.190238118171692):
            raise ValueError("Mini 128K의 LongRoPE 규격이 다르다")
    elif (m.get("phi3.rope.scaling.attn_factor", 1.0) != 1.0 or
          m.get("phi3.rope.scaling.original_context_length", 길이) != 길이 or any(k.startswith("rope_") for k in g.tensors)):
        raise ValueError("늘이기 없는 RoPE만 받는다")
    if len(g.tensors) != 6 * 층 + (4 if 넷미니 else 5 if 긴 else 3):
        raise ValueError("합친 qkv · gate/up과 모델에 맞는 출력 구성이 필요하다")
    v = copy.copy(g)
    v.tensors, v.meta = dict(g.tensors), dict(m)
    theta = v.meta.setdefault("phi3.rope.freq_base", 10000.0)
    if not math.isfinite(theta) or theta <= 1:
        raise ValueError("잘못된 RoPE 밑")
    for l in range(층):
        p = f"blk.{l}."
        구간(v.tensors, p + "attn_qkv.weight", d,
           [(p + f"attn_{k}.weight", n) for k, n in zip("qkv", (d, kv * hd, kv * hd))])
        구간(v.tensors, p + "ffn_up.weight", d,
           [(p + "ffn_gate.weight", f), (p + "ffn_up.weight", f)])
    return v
