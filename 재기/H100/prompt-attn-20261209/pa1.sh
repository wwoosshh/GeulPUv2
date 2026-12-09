#!/bin/bash
# 대용량처리 '긴 프롬프트의 시간은 어디서 드는가 — 진단'(GeulPUv2 문서/대용량처리.md — 재기 전에 적음): 원격 서버의 H100(NVL MIG 3g.47gb,
# 계정 a.gordillo), Qwen3-8B BF16 빠른(wgmma 모듈).
#   P1: 재기_걸음 의 프롬프트 모드 — 청크 512(서버와 같다)로 프롬프트 512 · 2,048 · 8,192, 청크 2,048 로 2,048 · 8,192 의 커널별 시간
#   P2: 프롬프트 어텐션 정수어텐션묶음 을 모듈 소스에서 글자로 바꾼 판 — V0 그대로 · V1 올리기 없이(비동기복사16 을 뺀다) · V2 올리기만
#       (기다림 뒤 계속.) · V3 · V4 실행 한도 SM 마다 블록 3 · 4 — 를 청크 512 의 프롬프트 2,048 · 8,192 에서(비트는 보지 않는다 — V1 · V2 는
#       일부러 틀린 셈). 끝에 V0 을 한 번 더(흔들림)
# da6 작업(dattn6)의 빌드(bin-new — 가지 perf/decode-attn-overlap b4b6125 = main + #394) · 모델 확인 · 입력을 쓴다. 받는 것 없음.
# ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다 적는다.
set -u
W=~/geulpu-woo
S=$W/dattn6
B=$S/bin-new
R=$W/pattn1
F8=$W/models/Qwen3-8B-BF16.gguf
mkdir -p $R
cd $W || exit 1
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
for f in $B/kernel-gen $B/ptx-backend $B/jaegi-step $S/mod/q3.json $S/in/long.bin $F8; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
say "  빌드 $(cat $B/built)"
rm -f $R/DONE
( while [ ! -e $R/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $R/gpu.log 2>&1 &
GPID=$!
trap 'touch $R/DONE; kill $GPID 2> /dev/null' EXIT

say "== 모듈 다섯"
python3 - $B $S $R <<'PY' || { say "멈춤: 모듈"; exit 1; }
import json, os, re, subprocess, sys
B, S, R = sys.argv[1:4]
d = json.load(open(f"{S}/mod/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
stem = f"{name}_sm90a_빠른_BF16"
gl = f"{R}/v.gl"
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + ["--빠른", "--BF16", "--wgmma"], capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-300:]); sys.exit(1)
글 = open(gl, encoding="utf-8").read()
한도 = "(* 실행한도 정수어텐션묶음 128 2 *)"
assert 글.count(한도) == 1, 글.count(한도)
i = 글.index(" 정수어텐션묶음]는")
s = 글.rfind("\n", 0, i) + 1
e = 글.index("\n}\n", i) + 3
몸 = 글[s:e]
기다림 = "        비동기기다리기(0).\n        동기화().\n"
assert 몸.count(기다림) == 1, 몸.count(기다림)
판들 = {
    "v0": (글[:s], 몸),
    "v1": (글[:s], "".join(줄 for 줄 in 몸.splitlines(keepends=True) if "비동기복사16(" not in 줄)),
    "v2": (글[:s], 몸.replace(기다림, 기다림 + "        계속.\n")),
    "v3": (글[:s].replace(한도, "(* 실행한도 정수어텐션묶음 128 3 *)"), 몸),
    "v4": (글[:s].replace(한도, "(* 실행한도 정수어텐션묶음 128 4 *)"), 몸),
}
for 이름, (앞, 새몸) in 판들.items():
    한도수 = {"v3": 3, "v4": 4}.get(이름, 2)
    assert 앞.count(f"(* 실행한도 정수어텐션묶음 128 {한도수} *)") == 1, 이름
    os.makedirs(f"{R}/{이름}", exist_ok=True)
    g2 = f"{R}/{이름}/{stem}.gl"
    open(g2, "w", encoding="utf-8", newline="\n").write(앞 + 새몸 + 글[e:])
    p = subprocess.run([f"{B}/ptx-backend", g2, "-o", f"{R}/{이름}/{stem}.ptx"], capture_output=True, text=True)
    if p.returncode or not os.path.exists(f"{R}/{이름}/{stem}.ptx"):
        print("ptx-backend failed", 이름, (p.stdout + p.stderr)[-300:]); sys.exit(1)
    os.remove(g2)
    t = open(f"{R}/{이름}/{stem}.ptx", encoding="ascii").read()
    k = t.index(".entry _G" + "정수어텐션묶음".encode("utf-8").hex() + "(")
    블록 = re.search(r"\.minnctapersm\s+(\d+)", t[k:t.index("{", k)])
    print(f"  {이름}: 비동기복사16 {새몸.count('비동기복사16(')} 줄 · 계속 {새몸.count('        계속.')} · 한도 {한도수} · PTX minnctapersm {블록.group(1) if 블록 else '-'} · {os.path.getsize(f'{R}/{이름}/{stem}.ptx') / 1e6:.1f} MB")
os.remove(gl)
open(f"{R}/stem.txt", "w", encoding="utf-8").write(stem)
PY
STEM=$(cat $R/stem.txt)
say "  v0 $(sha256sum < $R/v0/$STEM.ptx | cut -c1-16) · da6 의 새 모듈 $(sha256sum < $S/mod/$STEM.ptx | cut -c1-16)"

say "== P1 · P2 — 재기_걸음 프롬프트 모드"
run() {  # run 판 청크 프롬프트들 이름
  local v=$1 rows=$2 ps=$3 nm=$4
  local t0=$(date +%s)
  $B/jaegi-step $F8 $R/$v/$STEM.ptx $S/in/long.bin 9216 --프롬프트 $ps --rows $rows > $R/$nm.txt 2>&1; local rc=$?
  say "  $nm: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
}
run v0 512 512,2048,8192 p-v0-r512
run v0 2048 2048,8192 p-v0-r2048
for v in v1 v2 v3 v4; do run $v 512 2048,8192 p-$v-r512; done
run v0 512 2048,8192 p-v0b-r512

say "== 요약"
python3 - $R <<'PY'
import os, re, sys
R = sys.argv[1]
def 읽기(p):
    표, 지금 = {}, None
    if not os.path.exists(p):
        return 표
    for 줄 in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"프롬프트 (\d+) 실제 ms ([\d.]+) · 띄움 합 ms ([\d.]+)", 줄)
        if m:
            지금 = int(m[1]); 표[지금] = {"실제": float(m[2]), "합": float(m[3]), "커널": {}}; continue
        m = re.match(r"\s+([\d.]+) ms \(\s*\d+\) (\S+)$", 줄.rstrip())
        if m and 지금:
            표[지금]["커널"][m[2]] = float(m[1])
    return 표
어 = ("정수어텐션묶음", "정수묶음접기")
for nm in ("p-v0-r512", "p-v0-r2048"):
    t = 읽기(f"{R}/{nm}.txt")
    print(f"--- {nm}")
    for P in sorted(t):
        x = t[P]
        a = sum(x["커널"].get(k, 0) for k in 어)
        print(f"  프롬프트 {P}: 실제 {x['실제']:.1f} ms ({P / x['실제'] * 1000:,.0f} 토큰/초) · 띄움 합 {x['합']:.1f} · 어텐션+접기 {a:.1f} ({a / x['합'] * 100:.1f} %)")
        for k, v in sorted(x["커널"].items(), key=lambda kv: -kv[1])[:8]:
            print(f"      {v:9.1f} ms  {k}")
판 = {v: 읽기(f"{R}/p-{v}-r512.txt") for v in ("v0", "v1", "v2", "v3", "v4", "v0b")}
print("정수어텐션묶음 ms(청크 512) | 프롬프트 2,048 · 8,192 | ÷ V0")
for v in ("v0", "v0b", "v1", "v2", "v3", "v4"):
    xs = [판[v].get(P, {}).get("커널", {}).get("정수어텐션묶음") for P in (2048, 8192)]
    r = [(x / 판["v0"][P]["커널"]["정수어텐션묶음"]) if x and P in 판["v0"] else None for x, P in zip(xs, (2048, 8192))]
    print(f"  {v:4s} {' · '.join(f'{x:.1f}' if x else '-' for x in xs)} | {' · '.join(f'{y:.3f}' if y else '-' for y in r)}")
t8 = 판["v0"].get(8192)
if t8:
    a = t8["커널"].get("정수어텐션묶음", 0) + t8["커널"].get("정수묶음접기", 0)
    print(f"R1(프롬프트 8,192 의 어텐션 + 접기 몫 ≥ 50 % → 어텐션): {a / t8['합'] * 100:.1f} %")
    print(f"내기 효율(어림 0.475 초 ÷ V0 의 정수어텐션묶음): {0.475 / (t8['커널'].get('정수어텐션묶음', 1e9) / 1000) * 100:.0f} %")
PY
say "== 끝 · $(gpu)"
