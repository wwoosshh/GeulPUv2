#!/bin/bash
# 대용량처리 '끝에서 끝 — 생성 걸음의 고침 모두'(판단 기준: GeulPUv2 문서/대용량처리.md — 재기 전에 적음): 빈 행 건너뛰기(#393) · 조각 겹치기 ·
# 행 수마다의 격자(#394)를 넣은 서버를 B3-2 때와 같은 표로 vLLM 결정 모드와 같은 세션에서 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 서버 · 모델 · 1단계(hv1)의 입력 · eq.py · vLLM 환경 · B3-2 의 기준 빌드 · 모듈 — 없으면 멈춘다
#   1. 빌드: 가지 머리 → bin-new(server-cuda · kernel-gen · ptx-backend + t7b · jaegi-step · spec-test · long-test)
#   2. 모듈: Qwen3-8B BF16 --빠른 --BF16 --wgmma(이름 …_sm90a_빠른_BF16 — 앱과 같은 꼴). 기준 = bf16b32 의 bin-new · wgmma 모듈(그때 그대로)
#   3. 걸음(재기_걸음 --distinct-slots): 새(자동 격자) 깊이 640 · 2,048 × 행 1 · 8 · 16 · 32 · 64(기록), 긴 깊이 L — 자동 · 격자 128 을 번갈아
#      두 번: 깊이 4,096 · 8,192 × 행 8 · 16(최대 길이 8,256), 깊이 4,096 × 행 32(최대 길이 4,160)
#   4. 비트: 시험_7B(새), 시험_긴문맥 · 시험_추측(새), 서버의 같은 값(기준 서버의 하나씩 · 새 서버의 하나씩 · 동시 8 · 32 · 64 · 64 순서 섞음 ·
#      다시 띄운 뒤 동시 8)
#   5. 속도(같은 카드, 번갈아): 새 → vLLM 결정 모드 → 기준 → 새 → vLLM. 한 요청 · 동시(512 + 256) · 동시(1,000 + 200), 재기/H100/요청.py.
#      GPU 클럭 · 전력을 2 초마다. 끝에 속도표와 E1 · E2 · L
# 받는 것 없음. ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
NEWB=perf/decode-attn-overlap
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
Q3SUM=87c854a22b117c89                     # da1 · da2 · B3-2 · da4 · da5 의 시험_7B 요약(sha256 앞 16) — Qwen3-8B BF16 빠른
W=~/geulpu-woo
R=$W/dattn6
H1=$W/hv1
OB=$W/bf16b32                              # B3-2 작업 — 기준 빌드 · 모듈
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
BB=$OB/bin-new
BM=$OB/mod/$(cat $OB/mod/q3-wg.name 2> /dev/null).ptx
for f in $F8 $H8/config.json $H1/eq.py $H1/prompts.json $H1/in/t7b-q3.bin $H1/in/long.bin $PY $C/bin/nvcc $BB/server-cuda $BM; do
  [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }
done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $H1/prompts.json $R/ || exit 2
cp $H1/in/t7b-q3.bin $H1/in/long.bin $R/in/ || exit 2
say "  모델 $(basename $F8) $(stat -c %s $F8) B · vLLM $($PY -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1 | tail -n 1)"
say "  기준: $(cat $BB/built 2> /dev/null) · 모듈 $(basename $BM) $(sha256sum < $BM | cut -c1-16)"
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
git -C $W/GeulPUv2 fetch -q origin $NEWB 2> /dev/null || git -C $W/GeulPUv2 fetch -q origin refs/pull/394/head || { say "멈춤: 가지 fetch"; exit 1; }   # 병합 뒤 가지가 지워지면 PR 의 머리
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
O=$R/mod
mkdir -p $O
if ! [ -f $O/q3-wg.name ]; then
  [ -s $O/q3.json ] || $B/server-cuda --model-check $F8 > $O/q3.json 2> $R/log/mc-q3.err || { say "  모델 확인 실패"; exit 1; }
  python3 - $B $O <<'PY' || exit 1
import json, os, subprocess, sys, time
B, O = sys.argv[1:3]
d = json.load(open(f"{O}/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if not d.get("bf16_ok"):
    print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
stem = name + "_sm90a"                                         # 앱(앱/일.gl)과 같은 이름 — 엔진이 읽는 끝 _빠른_BF16 은 그대로
gl, ptx = f"{O}/{stem}_빠른_BF16.gl", f"{O}/{stem}_빠른_BF16.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + ["--빠른", "--BF16", "--wgmma"], capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
글 = open(ptx, encoding="ascii").read()
wg = 글.count("wgmma.mma_async")
if wg == 0:
    print("wgmma 명령이 없다"); sys.exit(1)
open(f"{O}/q3-wg.name", "w", encoding="utf-8").write(f"{stem}_빠른_BF16")
print(f"  모듈: {stem}_빠른_BF16 · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · wgmma {wg}")
PY
fi
NM=$O/$(cat $O/q3-wg.name).ptx
say "  기준 $(sha256sum < $BM | cut -c1-16) · 새 $(sha256sum < $NM | cut -c1-16)"

say "== 3. 걸음 — 재기_걸음 $(date -u +%T)"
stepr() {  # stepr 이름 최대길이 깊이들 행들 [격자]
  local nm=$1 ml=$2 ds=$3 rs=$4 g=${5:-}
  local out=$R/step/$nm.txt
  [ -f $R/done/step-$nm ] && return 0
  local ga=""; [ -n "$g" ] && ga="--net-grid $g"
  local t0=$(date +%s)
  $B/jaegi-step $F8 $NM $R/in/long.bin $ml --깊이 $ds --행 $rs --distinct-slots --번 10 $ga > $out 2>&1; local rc=$?
  say "  걸음 $nm: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"
  [ $rc -eq 0 ] && touch $R/done/step-$nm
}
stepr auto 2112 640,2048 1,8,16,32,64
for k in 1 2; do
  for g in auto 128; do
    ga=""; [ $g = 128 ] && ga=128
    stepr L8k-$g-$k 8256 4096,8192 8,16 $ga
    stepr L4k-$g-$k 4160 4096 32 $ga
  done
done
grep -E "^깊이" $R/step/auto.txt | sed -E 's/ · 띄움 합.*//' | cut -c1-80

say "== 4a. 비트 — 시험_7B 다섯 실행 경로(새) $(date -u +%T)"
bits_ok=1
O7=$R/bits/t7b
if [ ! -f $R/done/t7b ]; then
  rm -rf $O7; mkdir -p $O7
  t0=$(date +%s)
  $B/t7b $F8 $NM $R/in/t7b-q3.bin $O7 > $O7.log 2>&1; rc=$?
  rm -f $O7/*.bin
  say "  t7b: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O7.log | cut -c1-80)"
  [ $rc -eq 0 ] && grep -q '모두 같음 1' $O7/요약.txt 2> /dev/null && grep -q '오류칸 0' $O7/요약.txt && touch $R/done/t7b
fi
S7=$(sha256sum < $O7/요약.txt 2> /dev/null | cut -c1-16)
say "  요약 $S7 · 앞 작업들 $Q3SUM · $([ "$S7" = $Q3SUM ] && echo 같음 || echo 다름)"
[ "$S7" = $Q3SUM ] && [ -f $R/done/t7b ] || bits_ok=0

say "== 4b. 비트 — 시험_긴문맥 · 시험_추측(새) $(date -u +%T)"
if [ ! -f $R/done/long ]; then
  $B/long-test $F8 $NM $R/in/long.bin 9216 2048,8192 > $R/bits/long.log 2>&1; rc=$?
  say "  시험_긴문맥: rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-110)"
  [ $rc -eq 0 ] && grep -q "다른 경우 0" $R/bits/long.log && touch $R/done/long
fi
[ -f $R/done/long ] || bits_ok=0
if [ ! -f $R/done/spec ]; then
  $B/spec-test $F8 $NM $R/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
  say "  시험_추측: rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-110)"
  [ $rc -eq 0 ] && grep -q "다른 칸 0" $R/bits/spec.log && touch $R/done/spec
fi
[ -f $R/done/spec ] || bits_ok=0

g_start() {  # g_start 방식(new|base) 슬롯 문맥 기록이름
  local mode=$1 slots=$2 ctx=$3 name=$4
  local SB=$B/server-cuda P=$NM
  [ $mode = base ] && { SB=$BB/server-cuda; P=$BM; }
  setsid $SB $F8 --ptx $P --slots $slots --ctx $ctx --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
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
  g_start new 64 2048 eq-new || exit 3
  for spec in "alone|1|" "c8|8|" "c32|32|" "c64|64|" "c64s|64|--shuffle 7"; do
    IFS='|' read -r nm c ex <<< "$spec"
    python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/new-$nm.json --conc $c $ex >> $R/log/eq.log 2>&1 || say "  $nm 실패"
  done
  stop_server
  g_start new 64 2048 eq-new-2 || exit 3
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
g_block new g-new || exit 3
v_block v-bi || { say "== 멈춤: vLLM 결정 모드 서버가 뜨지 않았다 — 비교를 할 수 없다"; exit 3; }
g_block base g-base || exit 3
g_block new g-new-2 || exit 3
v_block v-bi-2 || say "vLLM 결정 모드의 다시 측정을 하지 못했다"

say "== 6. 요약 $(date -u +%T)"
python3 - $R <<'PY'
import glob, json, os, re, sys
R = sys.argv[1]
# 걸음 — L(자동 격자 ÷ 격자 128, 번갈아 두 번의 평균)
def 읽기(p):
    표, 지금 = {}, None
    for 줄 in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+)", 줄)
        if m:
            지금 = (int(m[1]), int(m[2])); 표[지금] = {"걸음": float(m[3])}; continue
        m = re.match(r"\s+([\d.]+) ms \(\s*\d+\) (\S+)$", 줄.rstrip())
        if m and 지금:
            표[지금][m[2]] = float(m[1])
    return 표
측 = {}
for p in glob.glob(f"{R}/step/L*-*-*.txt"):
    cfg, g, k = re.match(r"(L\w+)-(auto|128)-(\d)\.txt", os.path.basename(p)).groups()
    for key, v in 읽기(p).items():
        측.setdefault((key, g), []).append(v)
def 평균(key, g, 항):
    xs = [v[항] for v in 측.get((key, g), []) if 항 in v]
    return sum(xs) / len(xs) if xs else None
L = True
print("L — 깊이 행 | 걸음 ms 자동 · 128 · 자동÷128 | 어텐션 커널 ms 자동 · 128")
for key in sorted({k for k, _ in 측}):
    a, b = 평균(key, "auto", "걸음"), 평균(key, "128", "걸음")
    커 = "정수조각어텐션넷표4" if 평균(key, "auto", "정수조각어텐션넷표4") else "정수조각어텐션넷표"
    ka, kb = 평균(key, "auto", 커), 평균(key, "128", 커)
    r = a / b if a and b else None
    if r is None or r > 1.01:
        L = False
    print(f"  {key[0]} {key[1]} | {a:.2f} · {b:.2f} · {r:.3f} | {커[-2:]} {ka or 0:.2f} · {kb or 0:.2f}")
print(f"L(자동 격자 ÷ 격자 128 ≤ 1.01): {'통과' if L else '못 미침'}")
# 속도 — 새(g-new · g-new-2) · 기준(g-base) · vLLM(v-bi · v-bi-2)
p = f"{R}/speed/results.jsonl"
if not os.path.exists(p):
    print("속도 기록 없음"); sys.exit(0)
rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def 항목(r):
    if r["work"] == "prefill":
        return f"한 요청 프롬프트 {r['tokens']}"
    if r["work"] == "decode":
        return f"한 요청 생성 깊이 {r['depth']}"
    return f"동시 ({r['prompt']} + {r['new']}) {r['concurrency']}"
값 = {}
for r in rs:
    값.setdefault(항목(r), {})[r["tag"].rsplit("_", 1)[0]] = r["tok_per_s"]
판 = {}
print(f"{'항목':32s} {'새1':>9s} {'새2':>9s} {'새평균':>9s} {'기준':>9s} {'vLLM1':>9s} {'vLLM2':>9s} {'vLLM평균':>9s} {'새÷기준':>8s} {'새÷vLLM':>8s} {'두번차%':>8s}")
for k in sorted(값):
    v = 값[k]
    n1, n2, b = v.get("g-new"), v.get("g-new-2"), v.get("g-base")
    v1, v2 = v.get("v-bi"), v.get("v-bi-2")
    n = (n1 + n2) / 2 if n1 and n2 else (n1 or n2)
    vv = (v1 + v2) / 2 if v1 and v2 else (v1 or v2)
    차 = abs(n1 - n2) / n * 100 if n1 and n2 else float("nan")
    f = lambda x: f"{x:9.1f}" if x else f"{'-':>9s}"
    g = lambda x: f"{x:8.3f}" if x else f"{'-':>8s}"
    print(f"{k:32s} {f(n1)} {f(n2)} {f(n)} {f(b)} {f(v1)} {f(v2)} {f(vv)} {g(n / b if n and b else None)} {g(n / vv if n and vv else None)} {차:8.2f}")
    판[k] = (n, b, vv)
for 이름, 키 in (("새", 0), ("기준", 1), ("vLLM", 2)):
    t = 판.get("동시 (1000 + 200) 64")
    if t and t[키]:
        print(f"2,000 요청(1,000 + 200, 동시 64): {이름} {2000 * 200 / t[키] / 60:.1f} 분")
def 비(k):
    n, b, _ = 판.get(k, (None, None, None))
    return n / b if n and b else None
e1 = 비("동시 (512 + 256) 64")
e2k = ["한 요청 프롬프트 512", "한 요청 프롬프트 2048", "한 요청 프롬프트 8192", "한 요청 생성 깊이 64", "한 요청 생성 깊이 8192",
       "동시 (512 + 256) 1", "동시 (512 + 256) 4", "동시 (512 + 256) 8"]
e2 = [비(k) for k in e2k]
print(f"E1(동시 64 (512 + 256) 새 ÷ 기준 ≥ 1.08): {e1:.3f} → {'통과' if e1 >= 1.08 else '못 미침'}" if e1 else "E1: 값 없음")
print(f"E2(한 요청 · 동시 1 · 4 · 8 새 ÷ 기준 ≥ 0.98): {' · '.join(f'{x:.3f}' if x else '-' for x in e2)} → "
      f"{'통과' if all(x and x >= 0.98 for x in e2) else '못 미침'}")
PY

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu) · 비트 $([ $bits_ok = 1 ] && echo 통과 || echo 못미침)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
