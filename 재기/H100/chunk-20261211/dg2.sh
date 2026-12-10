#!/bin/bash
# 동시 8 이 느린 까닭 찾기 D3(GeulPUv2 문서/대용량처리.md '청크(서버의 --덩이)'의 '동시 8 이 느린 까닭 찾기' — 읽는 규칙은 재기 전에 올림):
# 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo). ch1 의 빌드(182997e) · 모듈 · 판 기억과 dg1 의 재기_걸음을 그대로 쓴다.
#   T1 엔진만: 재기_걸음을 서버와 같은 문맥(최대길이 1,280)으로 --깊이 640 --행 1,4,8,16 --distinct-slots --번 10, --rows 512 → 1,024 → 512 → 1,024
#   S 서버(--step-time, 슬롯 64, 동시 8(512 + 256)): 문맥 1,280 의 청크 512 · 1,024(같은 작업 안의 견줄 것), 문맥 2,112(재기_걸음과 같다)의
#     청크 512 · 1,024, 문맥 1,280 의 청크 768
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다. bash 의 변수 이름은 ASCII 만.
set -u
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
S=$W/chunk-ch1
R=$W/chunk-dg2
R1=$W/chunk-dg1
H1=$W/hv1
G=$W/geul-pin
F8=$W/models/Qwen3-8B-BF16.gguf
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
D=$S/src
B=$S/bin
PORT=44797
URL=http://127.0.0.1:$PORT
MODSHA=d196b9fd84be5182
mkdir -p $R/log
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig          # 다른 사용자의 폴더도 git 이 읽게(ch1 · dg1 과 같다)
git config --global --add safe.directory '*'
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
for f in $F8 $H1/in/long.bin $B/server-cuda $S/mod/name $R1/jaegi-step $D/재기/H100/요청.py; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
MODP=$S/mod/$(cat $S/mod/name).ptx
[ "$(sha256sum < $MODP | cut -c1-16)" = "$MODSHA" ] || { say "멈춤: 모듈 해시가 ch1 의 것($MODSHA)과 다르다"; exit 2; }
say "  빌드 $(cat $B/built) · 모듈 $(basename $MODP) ($MODSHA) · 재기_걸음 $(sha256sum < $R1/jaegi-step | cut -c1-16)"
export LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
rm -f $R/DONE
( while [ ! -e $R/DONE ]; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) > $R/gpu.log 2>&1 &
GPID=$!
PID=""
stop_server() {
  [ -n "$PID" ] || return 0
  kill -TERM -- -$PID 2> /dev/null; sleep 6; kill -KILL -- -$PID 2> /dev/null; wait $PID 2> /dev/null
  PID=""
  for i in $(seq 1 30); do python3 $D/재기/H100/기다림.py $URL 0 1 > /dev/null 2>&1 || break; sleep 2; done
  sleep 3
}
finish() { stop_server; touch $R/DONE; kill $GPID 2> /dev/null; }
trap finish EXIT

say "== T1 — 재기_걸음(엔진만) · 최대길이 1,280(서버의 문맥)"
for RUN in 512 1024 512b 1024b; do
  ROWS=${RUN%b}
  $R1/jaegi-step $F8 $MODP $H1/in/long.bin 1280 --깊이 640 --행 1,4,8,16 --distinct-slots --번 10 --rows $ROWS > $R/t1-$RUN.txt 2>&1
  say "  rows $RUN · rc $? · $(gpu)"
  grep -E "^엔진:|^깊이 " $R/t1-$RUN.txt | cut -c1-160
done

say "== S — --step-time 서버 · 동시 8(512 + 256)"
for SPEC in c1280-512 c1280-1024 c2112-512 c2112-1024 c1280-768; do
  CTX=${SPEC%%-*}; CTX=${CTX#c}
  CH=${SPEC##*-}
  setsid $B/server-cuda $F8 --ptx $MODP --slots 64 --ctx $CTX --chunk $CH --port $PORT --name m --no-spec --step-time > $R/log/s-$SPEC.server.log 2>&1 &
  PID=$!
  python3 $D/재기/H100/기다림.py $URL $PID 1800 || { say "  서버가 뜨지 않음($SPEC)"; tail -n 6 $R/log/s-$SPEC.server.log | cut -c1-300; stop_server; continue; }
  grep -a "줄였다\|GeulPU 서버" $R/log/s-$SPEC.server.log | cut -c1-160
  python3 $D/재기/H100/요청.py --url $URL --tag s-$SPEC --mode conc --conc 8 --out $R/s.jsonl --kind geulpu > $R/log/s-$SPEC.bench.log 2>&1 || say "  측정 실패 $SPEC"
  stop_server
  say "  $SPEC · $(tail -n 1 $R/s.jsonl | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print("토큰/초", round(r["tok_per_s"], 1))') · $(gpu)"
done

say "== 요약"
python3 - $R <<'PY'
import os, re, sys
R = sys.argv[1]
print("T1 — 행마다 그래프 ms(재기_걸음, 최대길이 1,280, 깊이 640)")
t1 = {}
for run in ("512", "1024", "512b", "1024b"):
    p = f"{R}/t1-{run}.txt"
    if not os.path.exists(p):
        continue
    cur = None
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+)", l)
        if m:
            cur = int(m.group(2))
            t1.setdefault(cur, {})[run] = [float(m.group(3)), {}]
            continue
        m2 = re.match(r"\s+([\d.]+) ms \(\s*(\d+)\) (\S+)", l)
        if m2 and cur is not None:
            t1[cur][run][1][m2.group(3)] = float(m2.group(1))
for b in sorted(t1):
    v = t1[b]
    g = lambda k: f"{v[k][0]:7.3f}" if k in v else "      -"
    r1 = v["1024"][0] / v["512"][0] if "1024" in v and "512" in v else float("nan")
    r2 = v["1024b"][0] / v["512b"][0] if "1024b" in v and "512b" in v else float("nan")
    print(f"  행 {b:>2}: 512 {g('512')} · 1024 {g('1024')} · 512b {g('512b')} · 1024b {g('1024b')} → 1024 ÷ 512 {r1:.3f} · {r2:.3f}")
if 8 in t1 and "512" in t1[8] and "1024" in t1[8]:
    print("  행 8 의 판마다 ms(512 → 1024):")
    a, c = t1[8]["512"][1], t1[8]["1024"][1]
    for k in sorted(set(a) | set(c), key=lambda k: -max(a.get(k, 0), c.get(k, 0))):
        print(f"    {k:28s} {a.get(k, float('nan')):8.3f} → {c.get(k, float('nan')):8.3f}")
print("S — 서버 --step-time(동시 8)")
for spec in ("c1280-512", "c1280-1024", "c2112-512", "c2112-1024", "c1280-768"):
    p = f"{R}/log/s-{spec}.server.log"
    if not os.path.exists(p):
        continue
    gpu8 = [0.0, 0]; n = 0; gap = 0.0
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r"걸음시간 걸음 (\d+) · .*?사이 ([\d.]+)", l)
        if m:
            n += int(m.group(1)); gap += float(m.group(2)) * int(m.group(1))
        m2 = re.search(r" · 8: ([\d.]+)\((\d+)\)", l)
        if m2 and "행별 GPU" in l:
            gpu8[0] += float(m2.group(1)) * int(m2.group(2)); gpu8[1] += int(m2.group(2))
    print(f"  {spec}: 행 8 의 GPU {gpu8[0] / max(gpu8[1], 1):.3f} ms({gpu8[1]} 걸음) · 걸음 사이 {gap / max(n, 1):.3f} ms")
PY
say "== 끝 · $(gpu)"
