#!/bin/bash
# 동시 8 이 느린 까닭 찾기(GeulPUv2 문서/대용량처리.md '청크(서버의 --덩이)'의 '동시 8 이 느린 까닭 찾기' — 읽는 규칙은 재기 전에 올림):
# 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo). ch1 의 빌드(182997e) · 모듈(…_sm90a_빠른_F16A_BF16 — 판 기억 파일도)을 그대로 쓴다.
#   D1 엔진만: 재기_걸음 --깊이 640 --행 1,4,8,16 --distinct-slots --번 10 을 --rows 512 · 1024 로(512 → 1,024 → 512 → 1,024)
#   D2 서버: --step-time 을 켠 서버(슬롯 64 · 문맥 1,280)에 동시 8(512 + 256) 세 번(재기/H100/요청.py) — 청크 512 → 1,024 → 512 → 1,024
# 받는 것 없음. ~/geulpu-woo 안에서만. GPU 의 클럭 · 전력을 2 초마다. bash 의 변수 이름은 ASCII 만.
set -u
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
S=$W/chunk-ch1
R=$W/chunk-dg1
H1=$W/hv1
G=$W/geul-pin
GC=$H1/bin-new/geulc
F8=$W/models/Qwen3-8B-BF16.gguf
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
D=$S/src
B=$S/bin
PORT=44796
URL=http://127.0.0.1:$PORT
MODSHA=d196b9fd84be5182
mkdir -p $R/log
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig          # 다른 사용자의 폴더도 git 이 읽게(ch1 · a34 와 같다 — 첫 띄움에서 빠뜨려 고정 판 확인이 멈췄다)
git config --global --add safe.directory '*'
say() { echo "[$(date -u +%T)] $*"; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say "== 시작 · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
for f in $F8 $GC $H1/in/long.bin $B/server-cuda $S/mod/name $D/재기/H100/요청.py; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(cat $GC.commit 2> /dev/null)" = "$PIN" ] || { say "멈춤: 글 컴파일러 $GC 가 고정 판 $PIN 이 아니다"; exit 2; }
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
MODP=$S/mod/$(cat $S/mod/name).ptx
[ "$(sha256sum < $MODP | cut -c1-16)" = "$MODSHA" ] || { say "멈춤: 모듈 해시가 ch1 의 것($MODSHA)과 다르다"; exit 2; }
say "  빌드 $(cat $B/built) · 모듈 $(basename $MODP) ($MODSHA)"
export LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
if ! [ -x $R/jaegi-step ]; then
  ( cd $D && GEUL_ROOT=$G $GC 엔진/재기_걸음.gl -o $R/jaegi-step ) > $R/log/build-jaegi.log 2>&1 || { say "멈춤: 재기_걸음 빌드"; tail -n 5 $R/log/build-jaegi.log; exit 1; }
fi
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

say "== D1 — 재기_걸음(엔진만)"
for RUN in 512 1024 512b 1024b; do
  ROWS=${RUN%b}
  $R/jaegi-step $F8 $MODP $H1/in/long.bin 2112 --깊이 640 --행 1,4,8,16 --distinct-slots --번 10 --rows $ROWS > $R/d1-$RUN.txt 2>&1
  say "  rows $RUN · rc $? · $(gpu)"
  grep -E "^엔진:|^깊이 " $R/d1-$RUN.txt | cut -c1-160
done

say "== D2 — --step-time 서버 · 동시 8(512 + 256)"
for RUN in 512 1024 512b 1024b; do
  CH=${RUN%b}
  setsid $B/server-cuda $F8 --ptx $MODP --slots 64 --ctx 1280 --chunk $CH --port $PORT --name m --no-spec --step-time > $R/log/d2-$RUN.server.log 2>&1 &
  PID=$!
  python3 $D/재기/H100/기다림.py $URL $PID 1800 || { say "  서버가 뜨지 않음($RUN)"; tail -n 6 $R/log/d2-$RUN.server.log | cut -c1-300; stop_server; exit 3; }
  python3 $D/재기/H100/요청.py --url $URL --tag d2-$RUN --mode conc --conc 8 --out $R/d2.jsonl --kind geulpu > $R/log/d2-$RUN.bench.log 2>&1 || say "  측정 실패 $RUN"
  stop_server
  say "  청크 $RUN · $(tail -n 1 $R/d2.jsonl | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print("토큰/초", round(r["tok_per_s"], 1))') · $(gpu)"
done

say "== 요약"
python3 - $R <<'PY'
import glob, json, os, re, statistics as st, sys
R = sys.argv[1]
print("D1 — 행마다 그래프 ms(재기_걸음, 깊이 640)")
d1 = {}
for run in ("512", "1024", "512b", "1024b"):
    p = f"{R}/d1-{run}.txt"
    if not os.path.exists(p):
        continue
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+) · 띄움 합 ms ([\d.]+)", l)
        if m:
            d1.setdefault(int(m.group(2)), {})[run] = (float(m.group(3)), float(m.group(4)))
for b in sorted(d1):
    v = d1[b]
    g = lambda k: f"{v[k][0]:7.3f}" if k in v else "      -"
    r1 = v["1024"][0] / v["512"][0] if "1024" in v and "512" in v else float("nan")
    r2 = v["1024b"][0] / v["512b"][0] if "1024b" in v and "512b" in v else float("nan")
    print(f"  행 {b:>2}: 512 {g('512')} · 1024 {g('1024')} · 512b {g('512b')} · 1024b {g('1024b')} → 1024 ÷ 512 {r1:.3f} · {r2:.3f}")
print("D2 — 서버 --step-time(동시 8 의 걸음 — 요청이 끝날 때 적는 줄의 합)")
for run in ("512", "1024", "512b", "1024b"):
    p = f"{R}/log/d2-{run}.server.log"
    if not os.path.exists(p):
        continue
    n = 0; acc = {}; gpu8 = [0.0, 0]
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r"걸음시간 걸음 (\d+) · 행 ([\d.]+) · 깊이 ([\d.]+) · ms/걸음: 사이 ([\d.]+)\(바퀴 앞 ([\d.]+) · 뒤 ([\d.]+)\) · 초안 ([\d.]+) · 표걸음 ([\d.]+) · 겹치기 ([\d.]+) · 기다림 ([\d.]+) · 토큰 ([\d.]+) · GPU ([\d.]+)", l)
        if m:
            k = int(m.group(1)); n += k
            for i, name in enumerate(("사이", "바퀴 앞", "바퀴 뒤", "초안", "표걸음", "겹치기", "기다림", "토큰", "GPU")):
                acc[name] = acc.get(name, 0.0) + float(m.group(4 + i)) * k
        m2 = re.search(r" · 8: ([\d.]+)\((\d+)\)", l)
        if m2 and "행별 GPU" in l:
            gpu8[0] += float(m2.group(1)) * int(m2.group(2)); gpu8[1] += int(m2.group(2))
    if n:
        parts = " · ".join(f"{k} {v / n:.3f}" for k, v in acc.items())
        print(f"  청크 {run}: 걸음 {n} · ms/걸음 {parts} · 행 8 의 GPU {gpu8[0] / max(gpu8[1], 1):.3f} ms({gpu8[1]} 걸음)")
p = f"{R}/d2.jsonl"
if os.path.exists(p):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        print(f"  {r['tag']}: 동시 8 토큰/초 {r['tok_per_s']:.1f}")
PY
say "== 끝 · $(gpu)"
