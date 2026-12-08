# 대용량 처리 4단계의 첫 측정 — 표로(판단 기준: GeulPUv2 문서/대용량처리.md 의 4단계).
#   python -I -X utf8 hv4a_table.py <hv4a 폴더(mma.json · prompt-*.txt)>
# 실제 선형층 속도: 재기_걸음 프롬프트 모드의 커널마다 ms 에서 이름에 '선형'이 있거나 '정수줄'로 시작하는 커널(2026-11-27 3단계와 같은 규칙)의 합.
# 정수 연산 = 토큰마다 선형층 곱셈 수 × 토큰 × 자리 짝 × 2 (16비트 가중치 빠른 모드 짝 2 — 가중치 두 자리 × 활성값 한 자리, k-양자화 빠른 1).
import json, os, re, sys

MACS = {"q3": 6_945_767_424, "q25": 6_525_288_448}       # Qwen3-8B · Qwen2.5-7B 의 선형층(층 모두, 출력 머리 빼고)
PAIRS = {"q3": 2, "q25": 1}
NAMES = {"q3": "Qwen3-8B 16비트 빠른", "q25": "Qwen2.5-7B Q4_K_M 빠른"}


def prompt_blocks(path):
    out, cur = {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"프롬프트 (\d+) 실제 ms ([\d.]+) · 띄움 합 ms ([\d.]+)", line)
        if m:
            cur = int(m.group(1))
            out[cur] = {"real": float(m.group(2)), "sum": float(m.group(3)), "kern": {}}
            continue
        m = re.match(r"\s+([\d.]+) ms \(\s*(\d+)\) (\S+)", line)
        if m and cur is not None:
            out[cur]["kern"][m.group(3)] = float(m.group(1))
    return out


def main():
    d = sys.argv[1]
    mma = json.load(open(os.path.join(d, "mma.json"), encoding="utf-8"))
    dev = mma["device"]
    print(f"## 시험 커널(레지스터만 — 천장) · {dev['name']} · SM {dev['sm']} · 최대 클럭 {dev['clock_khz'] / 1000:.0f} MHz\n")
    print("| 커널 | TOPS | SM · 클럭당 연산 |")
    print("|---|---|---|")
    for k, v in mma["kernels"].items():
        if "tops" in v:
            print(f"| {k} | {v['tops']:.1f} | {v['per_sm_per_clock_at_max']:,.0f} |")
        else:
            print(f"| {k} | 실패 | {v.get('error', '')[:80]} |")

    print("\n## 실제 선형층(재기_걸음 프롬프트 모드)\n")
    print("| 모델 · 모드 | 청크 | 프롬프트 | 실제 ms | 선형층 ms | 선형층 몫 | 선형층 TOPS |")
    print("|---|---|---|---|---|---|---|")
    real = {}
    for t in ("q3", "q25"):
        for rows in (512, 1024):
            p = os.path.join(d, f"prompt-{t}-fast-r{rows}.txt")
            if not os.path.exists(p):
                continue
            for P, b in sorted(prompt_blocks(p).items()):
                lin = sum(ms for n, ms in b["kern"].items() if "선형" in n or n.startswith("정수줄"))
                tops = MACS[t] * P * PAIRS[t] * 2 / (lin / 1000.0) / 1e12 if lin else 0.0
                real[(t, rows, P)] = tops
                print(f"| {NAMES[t]} | {rows} | {P:,} | {b['real']:,.1f} | {lin:,.1f} | {lin / b['sum'] * 100:.1f} % | {tops:.1f} |")

    print("\n## 판단\n")
    k = mma["kernels"]
    def best(prefix):
        c = [(v["tops"], n) for n, v in k.items() if n.startswith(prefix) and "tops" in v and (n == prefix or n[len(prefix):].startswith("_x"))]
        return max(c) if c else (None, None)
    for prefix, t in (("wgmma_s8_w16f", "q3"), ("wgmma_s8_q8f", "q25")):
        top, name = best(prefix)
        r = real.get((t, 512, 2048))
        if top and r:
            ratio = top / r
            verdict = "P2 를 계획한다(3 배 이상)" if ratio >= 3 else "P2 를 하지 않는다(1.5 배 아래)" if ratio < 1.5 else "사이 — 사용자와 정한다"
            print(f"- {prefix}: 천장 {top:.1f} TOPS({name}) ÷ 실제 {NAMES[t]} 선형층 {r:.1f} TOPS(프롬프트 2,048 · 청크 512) = {ratio:.2f} → {verdict}")
    for t in ("q3", "q25"):
        for P in (2048, 8192):
            a, b = real.get((t, 512, P)), real.get((t, 1024, P))
            if a and b:
                print(f"- 청크 1,024 ÷ 512 — {NAMES[t]} 프롬프트 {P:,}: 선형층 TOPS {b / a:.2f} 배")


if __name__ == "__main__":
    main()
