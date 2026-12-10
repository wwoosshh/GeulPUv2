#!/bin/bash
# GeulPU 와 vLLM — 모델 · 형식을 넓힌 비교(GeulPUv2 문서/vLLM비교.md — 읽는 규칙은 재기 전에 올림): 원격 서버의 H100(NVL MIG 3g.47gb,
# 계정 a.gordillo). 쌍마다 한 작업 안에서 GeulPU 빠른 → vLLM 기본 → vLLM 결정 → GeulPU 빠른 → vLLM 기본 → vLLM 결정 → GeulPU 정밀.
#   쌍: q3_8b(Qwen3-8B BF16) · l31_8b(Llama-3.1-8B-Instruct BF16) · q3_32b(Qwen3-32B Q8_0 ↔ FP8) · g4_26b(gemma-4-26B-A4B-it Q4_K_M ↔
#       FP8-dynamic) · q35_9b(Qwen3.5-9B BF16) — 가중치는 모두 원격 서버에 있다
#   잴 것: 재기/H100/요청.py(한 요청 · 동시(512 + 256) · 동시(1,000 + 200)), 같은 출력(1단계의 eq.py — 무작위 토큰 프롬프트 16 개 × 256
#   토큰, 혼자 · 동시 8 — 엔진 · 모드의 첫 덩어리에서), NLL(nll.py — 위키 글 넷 × 2,048 토큰 — 첫 덩어리에서). GPU 의 클럭 · 전력을 2 초마다.
#   GeulPU 의 모듈 · 청크는 앱과 같다(앱/일.gl 의 모듈준비 · 앱/상태.gl 의 청크인자넣기): 빠른 = kv8_ok 이면 --KV8(+ F2 · F2B), 아니고
#   bf16_ok 이면 --BF16(+ f16a_ok 이면 --F16어텐션) + H100 이면 --wgmma 와 청크 1,024, 그 밖은 --빠른 만. 정밀은 --빠른 없이(far_ok 이면 --먼).
#   슬롯은 동시 측정에 64 — 구조가 8 까지만 받으면 8, 메모리로 문맥이 1,280 아래로 줄거나 서버가 메모리 부족으로 뜨지 않으면 반으로.
#   빠른 모드가 없는 모델(구조표의 정밀만 — gemma-4-26B-A4B)은 GeulPU 쪽을 정밀 모드로 두 번(g-exact · g-exact-2). GeulPU 쪽이 실패해도
#   vLLM 쪽은 잰다. vLLM 이 최대 길이 31,232 의 KV 캐시를 잡지 못하면 16,384 로 다시(12-11 첫 실행에서 빠진 두 쌍 — 문서/vLLM비교.md).
# 받는 것 없음. ~/geulpu-woo 안에서만. 끝난 덩어리는 done/ 에 적고 다시 돌리면 건너뛴다. bash 의 변수 이름은 ASCII 만.
#   bash vc.sh [쌍 …]
set -u
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
R=$W/vcmp
H1=$W/hv1
G=$W/geul-pin
MD=$W/models
V=$W/vllm-venv
PY=$V/bin/python
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
INC=$C/targets/x86_64-linux/include
K=$W/cache
WIKI=$W/bf16b24/wiki.test.raw
PORT=44798
URL=http://127.0.0.1:$PORT
BR=docs/vllm-broad-compare      # main(8ac4bbb — #397 포함) + 이 비교의 도구(nll.py · 표.py) — 엔진 · 앱의 코드는 main 과 같다
PAIRS="${*:-q3_8b l31_8b q3_32b g4_26b q35_9b}"
mkdir -p $R/log $R/done $R/mod $R/speed $R/eq $R/nll
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig          # 다른 사용자의 폴더도 git 이 읽게
git config --global --add safe.directory '*'
export HF_HUB_OFFLINE=1 PIP_USER=0 XDG_CACHE_HOME=$K HF_HOME=$K/hf
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX
anon() { grep '^anon ' /sys/fs/cgroup/memory.stat | awk '{print int($2/1048576)}'; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say() { echo "[$(date -u +%T)] $*"; }

pair_files() {  # pair_files 쌍 → GG(GeulPU 파일) · HF(vLLM 가중치 폴더)
  case $1 in
    q3_8b) GG=$MD/Qwen3-8B-BF16.gguf; HF=$MD/Qwen3-8B ;;
    l31_8b) GG=$MD/Meta-Llama-3.1-8B-Instruct-BF16.gguf; HF=$MD/hf-Llama-3.1-8B-Instruct ;;
    q3_32b) GG=$MD/Qwen3-32B-Q8_0.gguf; HF=$MD/Qwen3-32B-FP8 ;;
    g4_26b) GG=$MD/gemma-4-26B-A4B-it-Q4_K_M.gguf; HF=$MD/gemma-4-26B-A4B-it-FP8-dynamic ;;
    q35_9b) GG=$MD/Qwen3.5-9B-BF16.gguf; HF=$MD/Qwen3.5-9B ;;
    *) return 1 ;;
  esac
}

say "== 0. 살피기 · anon $(anon) MiB · $(gpu) · 남은 디스크 $(df -h ~ | tail -1 | awk '{print $4}') · 쌍 $PAIRS"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
for P in $PAIRS; do
  pair_files $P || { say "멈춤: 모르는 쌍 $P"; exit 2; }
  for f in $GG $HF/config.json; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
done
for f in $H1/eq.py $WIKI $PY; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $R/ || exit 2
say "  vLLM $($PY -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1 | tail -n 1)"
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) >> $R/gpu.log 2>&1 &
GPID=$!
PID=""
D=$R/src
B=$R/bin
GSLOTS=0
stop_server() {
  [ -n "$PID" ] || return 0
  kill -TERM -- -$PID 2> /dev/null; sleep 6; kill -KILL -- -$PID 2> /dev/null; wait $PID 2> /dev/null
  PID=""
  for i in $(seq 1 30); do python3 $D/재기/H100/기다림.py $URL 0 1 > /dev/null 2>&1 || break; sleep 2; done
  sleep 3
}
finish() { stop_server; kill $GPID 2> /dev/null; }
trap finish EXIT

say "== 1. 빌드 $(date -u +%T)"
git -C $W/GeulPUv2 fetch -q origin $BR || { say "멈춤: fetch"; exit 1; }
NEWC=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)          # FETCH_HEAD 는 작업 트리마다 따로다 — 커밋 번호로
if ! [ -f $B/built ] || [ "$(cat $B/commit 2> /dev/null)" != "$NEWC" ]; then
  [ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $NEWC || exit 1
  git -C $D checkout -q --detach -f $NEWC && git -C $D clean -qfd || exit 1
  [ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$PIN" ] || { say "멈춤: 글 고정 판이 $PIN 이 아니다"; exit 1; }
  rm -rf $B; mkdir -p $B
  if [ -x $H1/bin-new/geulc ] && [ "$(cat $H1/bin-new/geulc.commit 2> /dev/null)" = "$PIN" ]; then cp $H1/bin-new/geulc $B/geulc; echo $PIN > $B/geulc.commit; fi
  bash $D/build-linux.sh $G $B > $R/log/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $R/log/build.log; exit 1; }
  echo $NEWC > $B/commit
  git -C $D log --oneline -1 | cut -c1-90 > $B/built
fi
say "  빌드: $(cat $B/built)"
export LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
VC=$D/재기/H100/vllm-compare-20261211
[ -f $VC/nll.py ] && [ -f $VC/표.py ] || { say "멈춤: $VC 의 nll.py · 표.py 가 없다(가지가 main 에 들어가기 전이면 BR 을 고친다)"; exit 1; }

# 같은 출력의 프롬프트 — 무작위 토큰(어느 어휘에도 있는 1,000 … 99,999), 짧은 것 8 · 긴 것 8
[ -f $R/eq/prompts.json ] || python3 - $R/eq/prompts.json <<'PY'
import hashlib, json, random, sys
r = random.Random(1612)
items = []
for i in range(16):
    n = r.randrange(16, 65) if i < 8 else r.randrange(300, 601)
    ids = [r.randrange(1000, 100000) for _ in range(n)]
    items.append({"name": f"rand-{i:02d}", "group": "short" if i < 8 else "long", "ids": ids,
                  "sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]})
json.dump({"meta": {"n": 16, "seed": 1612, "range": [1000, 100000]}, "items": items}, open(sys.argv[1], "w"))
print("  같은 출력의 프롬프트 16 개")
PY

mkmod() {  # mkmod 쌍 방식(fast|exact) — 앱과 같은 모듈 · 이름
  local P=$1 mode=$2
  [ -f $R/mod/$P-$mode.name ] && return 0
  [ -s $R/mod/$P.json ] || $B/server-cuda --model-check $GG > $R/mod/$P.json 2> $R/log/mc-$P.err || { say "  모델 확인 실패 $P"; head -3 $R/log/mc-$P.err; return 1; }
  python3 - $B $R/mod $P $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, P, mode = sys.argv[1:5]
d = json.load(open(f"{O}/{P}.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
extra, tail, stem = [], "", name
if mode == "fast":
    if d.get("exact_only"):
        print(f"  {P}: 이 모델은 정밀만(exact_only) — 빠른 모드가 없다"); sys.exit(3)
    extra, tail = ["--빠른"], "_빠른"
    if d.get("kv8_ok"):
        extra, tail = extra + ["--KV8"], "_빠른_KV8"
        if d.get("fast_attention_ok"):
            if d.get("f2b"):
                extra, tail = extra + ["--F2B"], "_빠른_F2B_KV8"
            else:
                extra, tail = extra + ["--F2"], "_빠른_F2_KV8"
    elif d.get("bf16_ok"):
        extra, tail = extra + ["--BF16"], "_빠른_BF16"
        if d.get("f16a_ok"):
            extra, tail = extra + ["--F16어텐션"], "_빠른_F16A_BF16"
        extra, stem = extra + ["--wgmma"], name + "_sm90a"      # H100(계산 능력 9.0) — 앱의 wgmma장치
elif d.get("far_ok"):
    extra = ["--먼"]
gl, ptx = f"{O}/{stem}{tail}.gl", f"{O}/{stem}{tail}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
open(f"{O}/{P}-{mode}.name", "w", encoding="utf-8").write(stem + tail)
print(f"  모듈 {P} {mode}: {stem}{tail} · 깃발 {' '.join(extra) or '없음'} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · {d.get('arch')}")
PY
}
mod() { echo $R/mod/$(cat $R/mod/$1-$2.name).ptx; }
chunkarg() { case "$(cat $R/mod/$1-$2.name)" in *_sm90a*) echo "--chunk 1024" ;; *) echo "" ;; esac; }
filt() { local out="" c; for c in ${1//,/ }; do [ $c -le $2 ] && out="$out,$c"; done; echo ${out#,}; }

g_start() {  # g_start 쌍 방식 슬롯 문맥 이름 → 0 이면 GSLOTS 에 실제 슬롯
  local P=$1 mode=$2 slots=$3 ctx=$4 name=$5
  while true; do
    setsid $B/server-cuda $GG --ptx $(mod $P $mode) --slots $slots --ctx $ctx $(chunkarg $P $mode) --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
    PID=$!
    local t0=$(date +%s)
    if python3 $D/재기/H100/기다림.py $URL $PID 2400; then
      local got=$(grep -ao "슬롯마다 문맥 [0-9]*" $R/log/$name.server.log | tail -1 | awk '{print $3}')
      if [ -n "$got" ] && [ "$got" -lt "$ctx" ] && [ $slots -gt 8 ]; then
        say "  $name: 슬롯 $slots 이면 문맥 $got(< $ctx) — 슬롯을 반으로"; stop_server; slots=$((slots / 2)); continue
      fi
      GSLOTS=$slots
      say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 슬롯 $slots · 문맥 ${got:-?} · $(grep -ao '덩이 [0-9]*' $R/log/$name.server.log | tail -1) · anon $(anon) MiB · $(gpu)"
      return 0
    fi
    if grep -aq "표 스텝이 없어 슬롯" $R/log/$name.server.log && [ $slots -gt 8 ]; then
      stop_server; say "  $name: 이 구조는 슬롯 8 까지"; slots=8; continue
    fi
    if grep -aq "out of memory" $R/log/$name.server.log && [ $slots -gt 8 ]; then
      cp $R/log/$name.server.log $R/log/$name.server-slots$slots.log
      stop_server; say "  $name: 슬롯 $slots 이 장치 메모리에 들지 않는다(엔진은 문맥을 1,024 아래로 줄이지 않는다) — 슬롯을 반으로"
      slots=$((slots / 2)); continue
    fi
    say "  GeulPU 서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3
  done
}
v_start() {  # v_start 결정(0|1) 이름 [최대 길이]
  local bi=$1 name=$2 mml=${3:-31232} mm=""
  grep -q "ConditionalGeneration" $HF/config.json && mm="--language-model-only"
  (
    export TRITON_CACHE_DIR=$K/triton TORCHINDUCTOR_CACHE_DIR=$K/inductor VLLM_CACHE_ROOT=$K/vllm
    export CUDA_HOME=$C PATH=$C/bin:$PATH LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-} LIBRARY_PATH=$T:$T/stubs:$C/lib:${LIBRARY_PATH:-}
    export CPATH=$INC:$C/include:${CPATH:-}
    export FLASHINFER_WORKSPACE_BASE=$K DG_JIT_CACHE_DIR=$K/deep_gemm TORCH_EXTENSIONS_DIR=$K/torch_ext VLLM_USE_FLASHINFER_SAMPLER=0
    [ $bi = 1 ] && export VLLM_BATCH_INVARIANT=1
    exec setsid $V/bin/vllm serve $HF --served-model-name m --port $PORT --seed 0 --generation-config vllm $mm \
        --max-model-len $mml --gpu-memory-utilization 0.92 --no-enable-prefix-caching
  ) > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  if ! python3 $D/재기/H100/기다림.py $URL $PID 2400; then
    if [ $mml -gt 16384 ] && grep -aq "estimated maximum model length" $R/log/$name.server.log; then
      cp $R/log/$name.server.log $R/log/$name.server-mml$mml.log
      stop_server; say "  $name: KV 캐시가 최대 길이 $mml 에 모자라다 — 16,384 로 다시(GeulPU 한 요청 서버의 문맥과 같다)"
      v_start $bi $name 16384; return $?
    fi
    say "  vLLM 서버가 뜨지 않음($name)"; grep -a "Error\|error:" $R/log/$name.server.log | sed 's/\x1b\[[0-9;]*m//g' | tail -n 4 | cut -c1-300; stop_server; return 3
  fi
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 최대 길이 $mml · anon $(anon) MiB · $(gpu)"
}
bench() {  # bench 태그 kind 방식(single|conc|conv) [동시 목록]
  local tag=$1 kind=$2 what=$3 list=${4:-1}
  local t0=$(date +%s)
  case $what in
    single) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_single --mode single --prefill 512,2048,8192 --depths 64,8192 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-single.bench.log 2>&1 ;;
    conc) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conc --mode conc --conc $list --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conc.bench.log 2>&1 ;;
    conv) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conv --mode conc --conc $list --conc-prompt 1000 --new 200 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conv.bench.log 2>&1 ;;
  esac || say "  측정 실패 $tag $what"
  printf '%s\t%s\t%s\n' "$tag.$what" "$t0" "$(date +%s)" >> $R/speed/blocks.tsv
  say "   $tag $what 끝 · $(( $(date +%s) - t0 )) 초 · $(gpu)"
}
eq_run() {  # eq_run 이름 kind — 같은 서버에서 혼자 · 동시 8
  local name=$1 kind=$2
  python3 $R/eq.py send --url $URL --kind $kind --prompts $R/eq/prompts.json --out $R/eq/$name-alone.json --conc 1 >> $R/log/eq.log 2>&1 || say "  같은 출력 실패 $name 혼자"
  python3 $R/eq.py send --url $URL --kind $kind --prompts $R/eq/prompts.json --out $R/eq/$name-c8.json --conc 8 >> $R/log/eq.log 2>&1 || say "  같은 출력 실패 $name 동시 8"
  python3 $R/eq.py compare $R/eq/$name-alone.json $R/eq/$name-c8.json > $R/eq/$name-compare.txt 2>&1
  say "   같은 출력 $name: $(tail -n 1 $R/eq/$name-compare.txt | cut -c1-150)"
}
nll_run() {  # nll_run 쌍 이름
  local P=$1 name=$2
  [ -s $R/nll/$P-ids.json ] || $PY $VC/nll.py ids $HF $WIKI $R/nll/$P-ids.json >> $R/log/nll.log 2>&1 || { say "  NLL 토큰 실패 $P"; tail -n 3 $R/log/nll.log | cut -c1-200; return 1; }
  python3 $VC/nll.py send $URL $R/nll/$P-ids.json $R/nll/$name.json --tag $name >> $R/log/nll.log 2>&1 || { say "  NLL 실패 $name"; tail -n 3 $R/log/nll.log | cut -c1-200; return 1; }
  say "   $(tail -n 1 $R/log/nll.log | cut -c1-120)"
}
g_block() {  # g_block 쌍 방식 태그 첫(1 이면 NLL · 같은 출력도)
  local P=$1 mode=$2 tag=$3 first=$4
  [ -f $R/done/$P.$tag ] && { say "  $P.$tag 건너뜀"; return 0; }
  say "######## $P GeulPU $mode ($tag) $(date -u +%T)"
  g_start $P $mode 1 16384 $P.$tag-single || return 3
  bench $P.$tag geulpu single
  [ $first = 1 ] && nll_run $P $P.$tag
  stop_server
  g_start $P $mode 64 1280 $P.$tag-conc || return 3
  bench $P.$tag geulpu conc $(filt 1,4,8,16,32,64 $GSLOTS)
  bench $P.$tag geulpu conv $(filt 8,16,32,64 $GSLOTS)
  [ $first = 1 ] && eq_run $P.$tag geulpu
  stop_server
  touch $R/done/$P.$tag
}
v_block() {  # v_block 쌍 결정(0|1) 태그 첫
  local P=$1 bi=$2 tag=$3 first=$4
  [ -f $R/done/$P.$tag ] && { say "  $P.$tag 건너뜀"; return 0; }
  [ -f $R/done/$P.${tag%-2}-refused ] && { say "  $P.$tag — 앞 덩어리에서 서버가 뜨지 않았다"; return 0; }
  say "######## $P vLLM $([ $bi = 1 ] && echo 결정 || echo 기본) ($tag) $(date -u +%T)"
  v_start $bi $P.$tag || { touch $R/done/$P.${tag%-2}-refused; return 0; }
  bench $P.$tag vllm single
  bench $P.$tag vllm conc 1,4,8,16,32,64
  bench $P.$tag vllm conv 8,16,32,64
  [ $first = 1 ] && nll_run $P $P.$tag
  [ $first = 1 ] && eq_run $P.$tag vllm
  stop_server
  touch $R/done/$P.$tag
}
pair_run() {  # GeulPU 쪽이 실패해도 vLLM 쪽은 잰다(12-11 첫 실행은 32B 의 vLLM 쪽까지 건너뛰었다)
  local P=$1 GM=fast g1=g-fast g2=g-fast-2
  pair_files $P
  say "==== 쌍 $P · GeulPU $(basename $GG) · vLLM $(basename $HF) $(date -u +%T)"
  mkmod $P exact || { say "  모듈 실패 $P(정밀) — GeulPU 없이 vLLM 만"; GM=none; }
  if [ $GM = fast ] && ! mkmod $P fast; then
    if python3 -c "import json, sys; sys.exit(0 if json.load(open('$R/mod/$P.json')).get('exact_only') else 1)"; then
      GM=exact g1=g-exact g2=g-exact-2
      say "  $P: 빠른 모드가 없는 모델 — GeulPU 쪽은 앱이 쓰는 정밀 모드를 두 번($g1 · $g2)"
    else
      GM=fastfail; say "  모듈 실패 $P(빠른) — GeulPU 는 정밀 한 번만"
    fi
  fi
  case $GM in fast|exact) g_block $P $GM $g1 1 ;; esac
  v_block $P 0 v-def 1
  v_block $P 1 v-bi 1
  case $GM in fast|exact) g_block $P $GM $g2 0 ;; esac
  v_block $P 0 v-def-2 0
  v_block $P 1 v-bi-2 0
  case $GM in fast|fastfail) g_block $P exact g-exact 1 ;; esac
  python3 $VC/표.py $R $P | cut -c1-220
  touch $R/done/$P
}

nll_bos() {  # nll_bos 쌍 — 맨 앞에 BOS 를 둔 NLL. GeulPU 는 표가 쓰는 방식(빠른 모드가 없으면 정밀)과 정밀, vLLM 은 기본만(결정은 기본과 같았다)
  local P=$1 m
  pair_files $P
  [ -s $R/nll/$P-bos-ids.json ] || $PY $VC/nll.py ids $HF $WIKI $R/nll/$P-bos-ids.json --bos >> $R/log/nll.log 2>&1 || { say "  NLL 토큰 실패 $P(BOS)"; tail -n 3 $R/log/nll.log | cut -c1-200; return 1; }
  say "  $(grep -a "bos-ids" $R/log/nll.log | tail -n 1 | cut -c1-160)"
  for m in fast exact; do
    [ -f $R/mod/$P-$m.name ] || continue
    [ -s $R/nll/$P.g-$m-bos.json ] && continue
    g_start $P $m 1 16384 $P.g-$m-bos || continue
    python3 $VC/nll.py send $URL $R/nll/$P-bos-ids.json $R/nll/$P.g-$m-bos.json --tag $P.g-$m-bos >> $R/log/nll.log 2>&1 || say "  NLL 실패 $P.g-$m-bos"
    say "   $(tail -n 1 $R/log/nll.log | cut -c1-120)"
    stop_server
  done
  if ! [ -s $R/nll/$P.v-def-bos.json ] && v_start 0 $P.v-def-bos; then
    python3 $VC/nll.py send $URL $R/nll/$P-bos-ids.json $R/nll/$P.v-def-bos.json --tag $P.v-def-bos >> $R/log/nll.log 2>&1 || say "  NLL 실패 $P.v-def-bos"
    say "   $(tail -n 1 $R/log/nll.log | cut -c1-120)"
    stop_server
  fi
}
if [ "${NLLBOS:-0}" = 1 ]; then      # NLLBOS=1 bash vc.sh 쌍 … — BOS 를 둔 NLL 만(12-11: Gemma 는 BOS 없이는 분포 밖이다)
  for P in $PAIRS; do say "==== NLL(BOS) $P $(date -u +%T)"; nll_bos $P; python3 $VC/표.py $R $P | grep -a "NLL" | cut -c1-220; done
  say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu)"
  exit 0
fi

for P in $PAIRS; do pair_run $P; done
say "== 모아서 $(date -u +%T)"
python3 $VC/표.py $R | cut -c1-220
say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
