#!/bin/bash
# 대용량처리 '어텐션 커널의 시간은 어디서 드는가 — 진단'(GeulPUv2 문서/대용량처리.md — 재기 전에 적음): 생성 걸음의 어텐션 커널
# 정수조각어텐션넷표4 를 모듈 소스에서 글자로 바꾼 판 셋 — V0 그대로 · V1 올리기 없이(비동기복사16 을 뺀다) · V2 올리기만(기다림 뒤 계속.) —
# 을 재기_걸음 으로 깊이 640 · 2,048 × 행 16 · 32 · 64 에서 잰다(비트는 보지 않는다 — V1 · V2 는 일부러 틀린 셈).
# 원격 B3-2 작업(bf16b32)의 빌드(bin-new — 가지 perf/bf16-wgmma-engine 19355f1) · 모델 확인 · 입력을 쓴다. 받는 것 없음. ~/geulpu-woo 안에서만.
set -u
W=~/geulpu-woo
S=$W/bf16b32
B=$S/bin-new
R=$W/dattn3d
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

say "== 모듈 셋"
python3 - $B $S $R <<'PY' || { say "멈춤: 모듈"; exit 1; }
import json, os, subprocess, sys
B, S, R = sys.argv[1:4]
d = json.load(open(f"{S}/mod/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
stem = f"{name}_sm90a_빠른_BF16"
gl = f"{R}/v.gl"
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + ["--빠른", "--BF16", "--wgmma"], capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-300:]); sys.exit(1)
글 = open(gl, encoding="utf-8").read()
i = 글.index("정수조각어텐션넷표4]는")
s = 글.rfind("\n", 0, i) + 1
e = 글.index("\n}\n", i) + 3
몸 = 글[s:e]
기다림 = "    비동기기다리기(0).\n    동기화().\n"
assert 몸.count(기다림) == 1, 몸.count(기다림)
판들 = {
    "v0": 몸,
    "v1": "".join(줄 for 줄 in 몸.splitlines(keepends=True) if "비동기복사16(" not in 줄),
    "v2": 몸.replace(기다림, 기다림 + "    계속.\n"),
}
for 이름, 새몸 in 판들.items():
    os.makedirs(f"{R}/{이름}", exist_ok=True)
    g2 = f"{R}/{이름}/{stem}.gl"
    open(g2, "w", encoding="utf-8", newline="\n").write(글[:s] + 새몸 + 글[e:])
    p = subprocess.run([f"{B}/ptx-backend", g2, "-o", f"{R}/{이름}/{stem}.ptx"], capture_output=True, text=True)
    if p.returncode or not os.path.exists(f"{R}/{이름}/{stem}.ptx"):
        print("ptx-backend failed", 이름, (p.stdout + p.stderr)[-300:]); sys.exit(1)
    os.remove(g2)
    print(f"  {이름}: 비동기복사16 {새몸.count('비동기복사16(')} 줄 · 계속 {새몸.count('    계속.')} · PTX {os.path.getsize(f'{R}/{이름}/{stem}.ptx') / 1e6:.1f} MB")
os.remove(gl)
open(f"{R}/stem.txt", "w", encoding="utf-8").write(stem)
PY
STEM=$(cat $R/stem.txt)

say "== 재기_걸음(깊이 640 · 2,048 × 행 16 · 32 · 64)"
for v in v0 v1 v2; do
  t0=$(date +%s)
  $B/jaegi-step $F8 $R/$v/$STEM.ptx $S/in/long.bin 2112 --깊이 640,2048 --행 16,32,64 --distinct-slots --번 10 > $R/step-$v.txt 2>&1; rc=$?
  say "  $v: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
done

say "== 요약(정수조각어텐션넷표4 ms — 36 층의 합)"
python3 - $R <<'PY'
import re, sys
R = sys.argv[1]
표 = {}
for v in ("v0", "v1", "v2"):
    지금 = None
    for 줄 in open(f"{R}/step-{v}.txt", encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+)", 줄)
        if m:
            지금 = (int(m[1]), int(m[2])); 표.setdefault(지금, {})[v + "걸음"] = float(m[3]); continue
        m = re.match(r"\s+([\d.]+) ms \(\s*\d+\) 정수조각어텐션넷표4$", 줄.rstrip())
        if m and 지금:
            표[지금][v] = float(m[1])
print("깊이 행 | V0 · V1(올리기 없이) · V2(올리기만) ms | V1/V0 · V2/V0 · (V1+V2)/V0 | 걸음 V0")
for k in sorted(표):
    t = 표[k]
    if all(x in t for x in ("v0", "v1", "v2")):
        print(f"{k[0]} {k[1]} | {t['v0']:.3f} · {t['v1']:.3f} · {t['v2']:.3f} | {t['v1'] / t['v0']:.3f} · {t['v2'] / t['v0']:.3f} · {(t['v1'] + t['v2']) / t['v0']:.3f} | {t.get('v0걸음', 0):.3f}")
PY
say "== 끝 · $(gpu)"
