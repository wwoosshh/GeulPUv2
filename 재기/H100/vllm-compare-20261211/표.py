#!/usr/bin/env python3
"""GeulPU 와 vLLM — 모델 · 형식을 넓힌 비교(문서/vLLM비교.md)의 표 — 읽는 규칙대로.

  python3 표.py <결과 폴더(vcmp)> [쌍 …]

칸마다 r = GeulPU 빠른 ÷ vLLM(토큰/초 — 기본 · 결정 모드 따로, 첫 번끼리 · 둘째 번끼리). 두 r 이 모두 1.05 넘으면 "앞섬", 모두 0.95
아래면 "뒤짐", 그 밖은 "비슷"(하나뿐이면 그 하나로 "(한 번)"). 일의 꼴 넷으로 모은다. NLL · 같은 출력 · 블록마다의 SM 클럭도.
빠른 모드가 없는 모델(gemma-4-26B-A4B)은 GeulPU 쪽이 정밀 모드 두 번(g-exact · g-exact-2) — r = GeulPU 정밀 ÷ vLLM.
"""
import json
import os
import re
import statistics
import sys

R = sys.argv[1]
ALL = ["q3_8b", "l31_8b", "q3_32b", "g4_26b", "q35_9b"]
PAIRS = sys.argv[2:] or ALL
NAME = {"q3_8b": "Qwen3-8B · BF16 GGUF ↔ BF16", "l31_8b": "Llama-3.1-8B-Instruct · BF16 GGUF ↔ BF16",
        "q3_32b": "Qwen3-32B · Q8_0 ↔ FP8", "g4_26b": "gemma-4-26B-A4B-it · Q4_K_M ↔ FP8-dynamic",
        "q35_9b": "Qwen3.5-9B · BF16 GGUF ↔ BF16"}
MODES = ["g-fast", "g-fast-2", "v-def", "v-def-2", "v-bi", "v-bi-2", "g-exact", "g-exact-2"]


def item(r):
    if r["work"] == "prefill":
        return ("긴 프롬프트" if r["tokens"] >= 2048 else "대화형", f"프롬프트 {r['tokens']}")
    if r["work"] == "decode":
        return ("대화형" if r["depth"] <= 64 else "긴 프롬프트", f"생성 깊이 {r['depth']}")
    c = r["concurrency"]
    cls = "대화형" if c == 1 else ("대량" if c >= 64 else "중간 규모")
    return (cls, f"동시 ({r['prompt']} + {r['new']}) {c}")


rows = []
p = f"{R}/speed/results.jsonl"
if os.path.exists(p):
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
val = {}
for r in rows:
    base = r["tag"].rsplit("_", 1)[0]          # 쌍.모드
    pair, mode = base.split(".", 1)
    cls, it = item(r)
    val.setdefault(pair, {}).setdefault((cls, it), {})[mode] = r["tok_per_s"]


def verdict(a, b):
    xs = [x for x in (a, b) if x is not None]
    if not xs:
        return "-"
    tail = "" if len(xs) == 2 else "(한 번)"
    if all(x > 1.05 for x in xs):
        return "앞섬" + tail
    if all(x < 0.95 for x in xs):
        return "뒤짐" + tail
    return "비슷" + tail


def ratio(v, g, x):
    return v[g] / v[x] if g in v and x in v and v[x] else None


# 블록마다 SM 클럭(전력 150 W 넘는 표본의 중앙)
clock = {}
gl, bt = f"{R}/gpu.log", f"{R}/speed/blocks.tsv"
if os.path.exists(gl) and os.path.exists(bt):
    samples = []
    for l in open(gl, encoding="utf-8", errors="replace"):
        q = l.replace(",", " ").split()
        try:
            samples.append((int(q[0]), float(q[1]), float(q[2])))
        except (ValueError, IndexError):
            pass
    for l in open(bt, encoding="utf-8"):
        name, t0, t1 = l.rstrip("\n").split("\t")
        cs = [c for t, c, w in samples if int(t0) <= t <= int(t1) and w > 150]
        if cs:
            clock[name] = statistics.median(cs)

모두 = {}
for P in PAIRS:
    v = val.get(P)
    if not v:
        continue
    gm = {m for x in v.values() for m in x}
    g1, g2 = "g-fast", "g-fast-2"
    if not ({"g-fast", "g-fast-2"} & gm) and "g-exact-2" in gm:      # 빠른 모드가 없는 모델 — GeulPU 쪽은 정밀 두 번
        g1, g2 = "g-exact", "g-exact-2"
    print(f"\n#### {P} — {NAME.get(P, P)}" + ("" if g1 == "g-fast" else " — GeulPU 쪽은 정밀 모드(이 모델은 빠른 모드가 없다)"))
    print(f"{'항목':28s} {'G빠른':>8s} {'G빠른2':>8s} {'V기본':>8s} {'V기본2':>8s} {'V결정':>8s} {'V결정2':>8s} {'G정밀':>8s} {'G정밀2':>8s}  "
          f"{'÷기본':>11s} {'÷결정':>11s}  기본과 · 결정과")
    for (cls, it) in sorted(v, key=lambda k: (["대화형", "중간 규모", "대량", "긴 프롬프트"].index(k[0]), k[1])):
        x = v[(cls, it)]
        f = lambda m: f"{x[m]:8.1f}" if m in x else f"{'-':>8s}"
        d1, d2 = ratio(x, g1, "v-def"), ratio(x, g2, "v-def-2")
        b1, b2 = ratio(x, g1, "v-bi"), ratio(x, g2, "v-bi-2")
        g = lambda a, b: (f"{a:.2f}" if a else "-") + "·" + (f"{b:.2f}" if b else "-")
        vd, vb = verdict(d1, d2), verdict(b1, b2)
        if g1 not in x and g2 not in x:          # GeulPU 가 받지 못하는 동시 수(슬롯 한도) — 그것도 위치다
            vd = "GeulPU 없음" if ("v-def" in x or "v-def-2" in x) else "-"
            vb = "GeulPU 없음" if ("v-bi" in x or "v-bi-2" in x) else "-"
        print(f"{it:28s} {f('g-fast')} {f('g-fast-2')} {f('v-def')} {f('v-def-2')} {f('v-bi')} {f('v-bi-2')} {f('g-exact')} {f('g-exact-2')}  "
              f"{g(d1, d2):>11s} {g(b1, b2):>11s}  {vd} · {vb}")
        모두.setdefault(("기본", cls), []).append(vd)
        모두.setdefault(("결정", cls), []).append(vb)
    # 요청 2,000 개(1,000 + 200) — 모드마다 가장 빠른 동시 수
    conv = {}
    for (cls, it), x in v.items():
        if it.startswith("동시 (1000 + 200)"):
            for m, tps in x.items():
                conv[m] = max(conv.get(m, 0), tps)
    if conv:
        print("  요청 2,000 개(1,000 + 200, 가장 빠른 동시 수): " + " · ".join(f"{m} {2000 * 200 / t / 60:.1f} 분" for m, t in sorted(conv.items())))
    # NLL · 같은 출력
    nl = []
    for m in MODES:
        q = f"{R}/nll/{P}.{m}.json"
        if os.path.exists(q):
            nl.append(f"{m} {json.load(open(q, encoding='utf-8'))['mean_nll']:.4f}")
    if nl:
        print("  NLL(위키 넷 × 2,048): " + " · ".join(nl))
    nb = []                                                    # 맨 앞에 BOS 를 둔 NLL(nll.py ids --bos — Gemma 는 BOS 없이는 분포 밖이다)
    for m in ("g-fast", "g-exact", "v-def"):
        q = f"{R}/nll/{P}.{m}-bos.json"
        if os.path.exists(q):
            nb.append(f"{m} {json.load(open(q, encoding='utf-8'))['mean_nll']:.4f}")
    if nb:
        print("  NLL(맨 앞 BOS + 2,047): " + " · ".join(nb))
    for m in MODES:
        q = f"{R}/eq/{P}.{m}-compare.txt"
        if os.path.exists(q):
            lines = [l.strip() for l in open(q, encoding="utf-8") if l.strip()]
            if lines:
                print(f"  같은 출력 {m}(혼자 ÷ 동시 8): {lines[-1][:120]}")
    for m in MODES:
        if os.path.exists(f"{R}/done/{P}.{m}-refused"):        # 까닭은 서버 기록의 첫 오류 줄 그대로(받지 않는 형식인지 다른 까닭인지)
            why, q = "", f"{R}/log/{P}.{m}.server.log"
            if os.path.exists(q):
                for l in open(q, encoding="utf-8", errors="replace"):
                    hit = re.search(r"(\w+(?:Error|Exception): .*)", re.sub(r"\x1b\[[0-9;]*m", "", l))
                    if hit:
                        why = hit.group(1).strip()[:160]
                        break
            print(f"  {m}: 서버가 뜨지 않았다 — {why or '오류 줄 없음'}(서버 기록 log/{P}.{m}.server.log)")
    cs = [(k, c) for k, c in clock.items() if k.startswith(P + ".")]
    low = [k for k, c in cs if c < 1700]
    if cs:
        print(f"  SM 클럭(덩어리마다 중앙): {min(c for _, c in cs):.0f} ~ {max(c for _, c in cs):.0f} MHz" + (f" — 1,700 아래: {', '.join(low)}" if low else ""))

if len(PAIRS) > 1 and 모두:
    print("\n#### 다섯 쌍을 모아 — 일의 꼴마다 앞섬 · 비슷 · 뒤짐(GeulPU 빠른 ÷ vLLM — 빠른 모드가 없는 모델은 정밀)")
    for 모드 in ("기본", "결정"):
        for cls in ("대화형", "중간 규모", "대량", "긴 프롬프트"):
            xs = [x for x in 모두.get((모드, cls), []) if x != "-"]
            if xs:
                n = lambda s: sum(1 for x in xs if x.startswith(s))
                print(f"  vLLM {모드} 모드와 · {cls:6s}: 앞섬 {n('앞섬')} · 비슷 {n('비슷')} · 뒤짐 {n('뒤짐')} · GeulPU 없음 {n('GeulPU')}(칸 {len(xs)})")
