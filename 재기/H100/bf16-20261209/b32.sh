#!/bin/bash
# BF16 행렬곱 B3-2(판단 기준: GeulPUv2 문서/BF16행렬곱.md 'B3-2 — 판단 기준' — 측정 전에 올림): 엔진이 Hopper 의 wgmma 판을 판 고르기의 후보로
# 쓴다 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo). 새 = 커널생성 --wgmma 의 모듈, 기준 = 같은 빌드 · --wgmma 없는 모듈.
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 서버 · 모델 · 1단계(hv1)의 입력 · eq.py · vLLM 환경 — 없으면 멈춘다
#   1. 빌드: 가지 머리 → bin-new(server-cuda · kernel-gen · ptx-backend + t7b · jaegi-step · spec-test · long-test)
#   2. 모듈: Qwen3-8B BF16 — 기준(--빠른 --BF16) · 새(--빠른 --BF16 --wgmma, 이름 …_sm90a_빠른_BF16 — 앱과 같은 꼴)
#   3. 생성 걸음(재기_걸음 --distinct-slots, 기록): 기준 · 새 — 깊이 640,2048 · 행 1,8,16,32,64
#   4. 비트: 시험_7B(기준 · 새 — 둘 다 da1 · da2 의 요약과 같아야 한다), 시험_긴문맥 · 시험_추측(새), 서버의 같은 값(새 모듈의 하나씩 · 동시 8 · 32 ·
#      64 · 순서 섞음 · 다시 띄운 뒤 동시 8, 기준 모듈의 하나씩)
#   5. 속도(같은 카드, 번갈아): 새 → vLLM 결정 모드 → 기준 → 새 → vLLM. 한 요청 · 동시(512 + 256) · 동시(1,000 + 200), 재기/H100/요청.py.
#      GPU 클럭 · 전력을 2 초마다. 끝에 새 모듈의 판 기억(행 묶음마다 고른 판 — 400 이 wgmma 판)
# 받는 것 없음. ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
NEWB=perf/bf16-wgmma-engine
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
Q3SUM=87c854a22b117c89                     # da1 · da2 의 시험_7B 요약(sha256 앞 16) — Qwen3-8B BF16 빠른
W=~/geulpu-woo
R=$W/bf16b32
H1=$W/hv1
G=$W/geul-pin
M=$W/models
F8=$M/Qwen3-8B-BF16.gguf
H8=$M/Qwen3-8B
V=$W/vllm-venv
PY=$V/bin/python
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
PORT=44795
URL=http://127.0.0.1:$PORT
mkdir -p $R/log $R/done $R/bits $R/step $R/speed $R/eq $R/in
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
export HF_HUB_OFFLINE=1 PIP_USER=0 XDG_CACHE_HOME=$K HF_HOME=$K/hf
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX          # 이 서버의 numpy(OpenBLAS 0.3.20)가 CPU 를 잘못 알아 큰 fp64 곱이 틀린다(2026-11-10)
anon() { grep '^anon ' /sys/fs/cgroup/memory.stat | awk '{print int($2/1048576)}'; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say() { echo "[$(date -u +%T)] $*"; }

say "== 0. 살피기 · anon $(anon) MiB · $(gpu) · 남은 디스크 $(df -h ~ | tail -1 | awk '{print $4}')"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
for f in $F8 $H8/config.json $H1/eq.py $H1/prompts.json $H1/in/t7b-q3.bin $H1/in/long.bin $PY $C/bin/nvcc; do
  [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }
done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $H1/prompts.json $R/ || exit 2
cp $H1/in/t7b-q3.bin $H1/in/long.bin $R/in/ || exit 2
say "  모델 $(basename $F8) $(stat -c %s $F8) B · vLLM $($PY -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1 | tail -n 1)"
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) >> $R/gpu.log 2>&1 &
GPID=$!
PID=""
stop_server() {
  [ -n "$PID" ] || return 0
  kill -TERM -- -$PID 2> /dev/null; sleep 6; kill -KILL -- -$PID 2> /dev/null; wait $PID 2> /dev/null
  PID=""
  for i in $(seq 1 30); do python3 $R/src-new/재기/H100/기다림.py $URL 0 1 > /dev/null 2>&1 || break; sleep 2; done
  sleep 3
}
finish() { stop_server; kill $GPID 2> /dev/null; }
trap finish EXIT

say "== 1. 빌드 $(date -u +%T)"
git -C $W/GeulPUv2 fetch -q origin $NEWB || { say "멈춤: 가지 fetch"; exit 1; }
NEWC=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)          # FETCH_HEAD 는 작업 트리마다 따로다 — 커밋 번호로
D=$R/src-new; B=$R/bin-new
if ! [ -f $B/built ] || [ "$(cat $B/commit 2> /dev/null)" != "$NEWC" ]; then
  [ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $NEWC || exit 1
  git -C $D checkout -q --detach -f $NEWC && git -C $D clean -qfd || exit 1
  [ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$PIN" ] || { say "멈춤: 글 고정 판이 $PIN 이 아니다"; exit 1; }
  rm -rf $B; mkdir -p $B
  if [ -x $H1/bin-new/geulc ] && [ "$(cat $H1/bin-new/geulc.commit 2> /dev/null)" = "$PIN" ]; then cp $H1/bin-new/geulc $B/geulc; echo $PIN > $B/geulc.commit; fi
  bash $D/build-linux.sh $G $B > $R/log/build-new.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $R/log/build-new.log; exit 1; }
  for p in 시험_7B:t7b 재기_걸음:jaegi-step 시험_추측:spec-test 시험_긴문맥:long-test; do
    ( cd $D && GEUL_ROOT=$G $B/geulc 엔진/${p%%:*}.gl -o $B/${p##*:} ) > $R/log/build-${p##*:}.log 2>&1 || { say "멈춤: ${p##*:} 빌드"; tail -n 5 $R/log/build-${p##*:}.log; exit 1; }
  done
  echo $NEWC > $B/commit
  git -C $D log --oneline -1 | cut -c1-90 > $B/built
fi
say "  새: $(cat $B/built)"

say "== 2. 모듈 $(date -u +%T)"
mkmod() {  # mkmod 방식(base|wg)
  local mode=$1
  local O=$R/mod
  mkdir -p $O
  [ -f $O/q3-$mode.name ] && return 0
  [ -s $O/q3.json ] || $B/server-cuda --model-check $F8 > $O/q3.json 2> $R/log/mc-q3.err || { say "  모델 확인 실패"; return 1; }
  python3 - $B $O $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, mode = sys.argv[1:4]
d = json.load(open(f"{O}/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if not d.get("bf16_ok"):
    print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
extra, stem = ["--빠른", "--BF16"], name
if mode == "wg":
    extra, stem = extra + ["--wgmma"], name + "_sm90a"           # 앱(앱/일.gl)과 같은 이름 — 엔진이 읽는 끝 _빠른_BF16 은 그대로
gl, ptx = f"{O}/{stem}_빠른_BF16.gl", f"{O}/{stem}_빠른_BF16.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
글 = open(ptx, encoding="ascii").read()
wg = 글.count("wgmma.mma_async")
대상 = [x for x in 글[:600].splitlines() if x.startswith(".target")]
if (mode == "wg") != (wg > 0):
    print(f"wgmma 명령 {wg} 개 — 방식 {mode} 와 맞지 않다"); sys.exit(1)
open(f"{O}/q3-{mode}.name", "w", encoding="utf-8").write(f"{stem}_빠른_BF16")
print(f"  모듈 {mode}: {stem}_빠른_BF16 · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · {대상} · wgmma {wg}")
PY
}
mod() { echo $R/mod/$(cat $R/mod/q3-$1.name).ptx; }      # mod 방식
mkmod base && mkmod wg || exit 1
say "  기준 $(sha256sum < $(mod base) | cut -c1-16) · 새 $(sha256sum < $(mod wg) | cut -c1-16)"

say "== 3. 생성 걸음(기록) — 재기_걸음 $(date -u +%T)"
stepm() {  # stepm 방식
  local mode=$1
  local out=$R/step/$mode.txt
  [ -f $R/done/step-$mode ] && return 0
  local t0=$(date +%s)
  $B/jaegi-step $F8 $(mod $mode) $R/in/long.bin 2112 --깊이 640,2048 --행 1,8,16,32,64 --distinct-slots --번 10 > $out 2>&1; local rc=$?
  say "  걸음 $mode: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
  grep -E "^깊이" $out | sed -E 's/ · 띄움 합.*//' | cut -c1-80
  [ $rc -eq 0 ] && touch $R/done/step-$mode
}
stepm base
stepm wg

say "== 4a. 비트 — 시험_7B 다섯 실행 경로 $(date -u +%T)"
run7() {  # run7 방식
  local mode=$1
  local O=$R/bits/t7b-$mode
  [ -f $R/done/t7b-$mode ] && return 0
  rm -rf $O; mkdir -p $O
  local t0=$(date +%s)
  $B/t7b $F8 $(mod $mode) $R/in/t7b-q3.bin $O > $O.log 2>&1
  local rc=$?
  rm -f $O/*.bin
  say "  t7b $mode: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O.log | cut -c1-80)"
  [ $rc -eq 0 ] && grep -q '모두 같음 1' $O/요약.txt 2> /dev/null && grep -q '오류칸 0' $O/요약.txt && touch $R/done/t7b-$mode
}
bits_ok=1
요약() { sha256sum < $R/bits/t7b-$1/요약.txt 2> /dev/null | cut -c1-16; }
run7 base
run7 wg
a=$(요약 base); b=$(요약 wg)
say "  BF16 요약: 기준 $a · 새 $b · da1 · da2 $Q3SUM · $([ "$a" = $Q3SUM ] && [ "$b" = $Q3SUM ] && echo 같음 || echo 다름)"
[ "$a" = $Q3SUM ] && [ "$b" = $Q3SUM ] || bits_ok=0
for t in base wg; do [ -f $R/done/t7b-$t ] || bits_ok=0; done

say "== 4b. 비트 — 시험_긴문맥 · 시험_추측(새) $(date -u +%T)"
P=$(mod wg)
if [ ! -f $R/done/long ]; then
  $B/long-test $F8 $P $R/in/long.bin 9216 2048,8192 > $R/bits/long.log 2>&1; rc=$?
  say "  시험_긴문맥: rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-110)"
  [ $rc -eq 0 ] && grep -q "다른 경우 0" $R/bits/long.log && touch $R/done/long || bits_ok=0
fi
if [ ! -f $R/done/spec ]; then
  $B/spec-test $F8 $P $R/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
  say "  시험_추측: rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/spec || bits_ok=0
fi

g_start() {  # g_start 방식(wg|base) 슬롯 문맥 기록이름
  local mode=$1 slots=$2 ctx=$3 name=$4
  setsid $B/server-cuda $F8 --ptx $(mod $mode) --slots $slots --ctx $ctx --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $R/src-new/재기/H100/기다림.py $URL $PID 1800 || { say "  GeulPU 서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · $mode · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
}

say "== 4c. 비트 — 서버의 같은 값(eq.py) $(date -u +%T)"
E=$R/eq
if [ ! -f $R/done/eq ]; then
  g_start base 64 2048 eq-base || exit 3
  python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/base-alone.json --conc 1 >> $R/log/eq.log 2>&1 || say "  base alone 실패"
  stop_server
  g_start wg 64 2048 eq-new || exit 3
  for spec in "alone|1|" "c8|8|" "c32|32|" "c64|64|" "c64s|64|--shuffle 7"; do
    IFS='|' read -r nm c ex <<< "$spec"
    python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/new-$nm.json --conc $c $ex >> $R/log/eq.log 2>&1 || say "  $nm 실패"
  done
  stop_server
  g_start wg 64 2048 eq-new-2 || exit 3
  python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/new-restart.json --conc 8 >> $R/log/eq.log 2>&1 || say "  다시 띄움 실패"
  stop_server
  python3 $R/eq.py compare $E/base-alone.json $E/new-alone.json $E/new-c8.json $E/new-c32.json $E/new-c64.json $E/new-c64s.json $E/new-restart.json > $E/compare.txt 2>&1
  cut -c1-160 $E/compare.txt
  touch $R/done/eq
fi
[ $bits_ok = 1 ] || say "== 비트에서 못 미침이 있다 — 속도는 기록으로만 잰다"

say "== 5. 속도 $(date -u +%T)"
v_start() {  # v_start 기록이름
  local name=$1
  (
    export TRITON_CACHE_DIR=$K/triton TORCHINDUCTOR_CACHE_DIR=$K/inductor VLLM_CACHE_ROOT=$K/vllm
    export CUDA_HOME=$C PATH=$C/bin:$PATH LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-} LIBRARY_PATH=$T:$T/stubs:$C/lib:${LIBRARY_PATH:-}
    export CPATH=$C/targets/x86_64-linux/include:$C/include:${CPATH:-}
    export FLASHINFER_WORKSPACE_BASE=$K DG_JIT_CACHE_DIR=$K/deep_gemm TORCH_EXTENSIONS_DIR=$K/torch_ext VLLM_USE_FLASHINFER_SAMPLER=0
    export VLLM_BATCH_INVARIANT=1
    exec setsid $V/bin/vllm serve $H8 --served-model-name m --port $PORT --seed 0 --generation-config vllm \
        --max-model-len 31232 --gpu-memory-utilization 0.92 --no-enable-prefix-caching
  ) > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $R/src-new/재기/H100/기다림.py $URL $PID 2400 || { say "  vLLM 서버가 뜨지 않음($name)"; grep -a "Error\|error:" $R/log/$name.server.log | sed 's/\x1b\[[0-9;]*m//g' | tail -n 4 | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · $(gpu)"
}
bench() {  # bench 태그 kind 방식(single|conc|conv)
  local tag=$1 kind=$2 what=$3
  local t0=$(date +%s)
  case $what in
    single) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_single --mode single --prefill 512,2048,8192 --depths 64,8192 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-single.bench.log 2>&1 ;;
    conc) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conc --mode conc --conc 1,4,8,16,32,64 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conc.bench.log 2>&1 ;;
    conv) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conv --mode conc --conc 16,32,64 --conc-prompt 1000 --new 200 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conv.bench.log 2>&1 ;;
  esac || say "  측정 실패 $tag $what"
  printf '%s\t%s\t%s\n' "$tag.$what" "$t0" "$(date +%s)" >> $R/speed/blocks.tsv
  say "   $tag $what 끝 · $(( $(date +%s) - t0 )) 초 · $(gpu)"
}
g_block() {  # g_block 방식 태그
  local mode=$1 tag=$2
  [ -f $R/done/$tag ] && { say "  $tag 건너뜀"; return 0; }
  say "######## GeulPU $mode ($tag) $(date -u +%T)"
  g_start $mode 1 16384 $tag-single || return 3
  bench $tag geulpu single
  stop_server
  g_start $mode 64 1280 $tag-conc || return 3
  bench $tag geulpu conc
  bench $tag geulpu conv
  stop_server
  touch $R/done/$tag
}
v_block() {  # v_block 태그
  local tag=$1
  [ -f $R/done/$tag ] && { say "  $tag 건너뜀"; return 0; }
  say "######## vLLM 결정 모드 ($tag) $(date -u +%T)"
  v_start $tag || return 3
  bench $tag vllm single
  bench $tag vllm conc
  bench $tag vllm conv
  stop_server
  touch $R/done/$tag
}
g_block wg g-new || exit 3
v_block v-bi || { say "== 멈춤: vLLM 결정 모드 서버가 뜨지 않았다 — 비교를 할 수 없다"; exit 3; }
g_block base g-base || exit 3
g_block wg g-new-2 || exit 3
v_block v-bi-2 || say "vLLM 결정 모드의 다시 측정을 하지 못했다"

say "== 6. 새 모듈의 판 기억(행 묶음 · 행렬곱 열쇠 · 고름 — 400 이 wgmma 판) $(date -u +%T)"
for f in $R/mod/*_sm90a_빠른_BF16.ptx.판기억-*.txt; do
  [ -f "$f" ] || continue
  cp "$f" $R/speed/
  awk 'NR > 2 { n++; if ($3 == 400) w++ } END { printf "  줄 %d · wgmma 판 %d\n", n, w }' "$f"
  awk 'NR > 2 && $3 == 400 { printf "%s ", $1 } END { print "" }' "$f" | tr ' ' '\n' | sort -n | uniq -c | awk '{ printf "  행 묶음 %s: wgmma %s 번\n", $2, $1 }'
done

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu) · 비트 $([ $bits_ok = 1 ] && echo 통과 || echo 못미침)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
