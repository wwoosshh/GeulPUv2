#!/bin/bash
# BF16 행렬곱 B2-4(판단 기준: GeulPUv2 문서/BF16행렬곱.md 'B2-4 — 판단 기준' — 측정 전에 올림): 품질 B″(BF16 모델 셋 · llama.cpp b13075 막대)와
# 속도(Qwen3-8B BF16 — GeulPU BF16 빠른 · vLLM 결정 모드, 1단계의 틀) — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 서버 · 모델 · HF 가중치 · wikitext-2(이 PC 에서 올림) — 없으면 멈춘다
#   1. 빌드: GeulPU(가지 머리) → bin-new. llama.cpp b13075(c0bdc415 — 이 날의 최신 공식 판)를 받아 CUDA sm_90 공유 라이브러리로(백엔드는
#      따로 불러오는 꼴 — 재기/라마.py 가 ggml_backend_load_all_from_path 로) → $W/llama-b13075cu
#   2. BF16 GGUF 둘: hf-Qwen2.5-7B-Instruct · hf-Llama-3.1-8B-Instruct → convert_hf_to_gguf.py --outtype bf16(모델 내려받기 없음)
#   3. 모델마다(Qwen3-8B · Qwen2.5-7B · Llama-3.1-8B): 모듈(정밀 · W16 빠른 · BF16), 새 두 모델은 BF16 모듈의 시험_7B 다섯 길, 품질 B″
#      (시험/품질.py 입력 · 라마(KV f16) · 시험_7B --한길 셋 · 견주기) — 로짓은 견준 뒤 지운다
#   4. 속도(Qwen3-8B BF16): BF16 → vLLM 결정 모드 → W16 빠른 → BF16 → vLLM(번갈아 — W16 은 첫 번에만). 한 요청 · 동시(512 + 256) ·
#      동시(1,000 + 200), 재기/H100/요청.py. GPU 클럭 · 전력을 2 초마다
# 받는 것: llama.cpp 소스(github.com/ggml-org/llama.cpp 의 b13075, 얕은 복제). ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시
# 돌리면 건너뛴다.
set -u
NEWB=perf/bf16-b24
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
LT=b13075
LC=c0bdc415ba4e845d6d26dc952148a2be50bd4201
W=~/geulpu-woo
R=$W/bf16b24
H1=$W/hv1
G=$W/geul-pin
M=$W/models
F8=$M/Qwen3-8B-BF16.gguf
H8=$M/Qwen3-8B
FQ=$M/Qwen2.5-7B-Instruct-BF16.gguf
FL=$M/Meta-Llama-3.1-8B-Instruct-BF16.gguf
V=$W/vllm-venv
PY=$V/bin/python
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
K=$W/cache
LB=$W/llama-${LT}cu
PORT=44793
URL=http://127.0.0.1:$PORT
mkdir -p $R/log $R/done $R/bits $R/quality $R/speed $R/mod-new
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
for f in $F8 $H8/config.json $M/hf-Qwen2.5-7B-Instruct/config.json $M/hf-Llama-3.1-8B-Instruct/config.json $R/wiki.test.raw $H1/in/t7b-q3.bin $PY $C/bin/nvcc $C/bin/cmake; do
  [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }
done
[ "$(sha256sum < $R/wiki.test.raw | cut -c1-16)" = "173c87a53759e020" ] || say "  (wikitext-2 의 해시가 기대와 다르다 — $(sha256sum < $R/wiki.test.raw | cut -c1-16))"
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
say "  vLLM $($PY -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1 | tail -n 1)"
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

say "== 1a. 빌드 — GeulPU $(date -u +%T)"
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
  ( cd $D && GEUL_ROOT=$G $B/geulc 엔진/시험_7B.gl -o $B/t7b ) > $R/log/build-t7b.log 2>&1 || { say "멈춤: t7b 빌드"; tail -n 5 $R/log/build-t7b.log; exit 1; }
  echo $NEWC > $B/commit
  git -C $D log --oneline -1 | cut -c1-90 > $B/built
fi
say "  새: $(cat $B/built)"

say "== 1b. 빌드 — llama.cpp $LT $(date -u +%T)"
LS=$W/llama-$LT-src
if ! [ -f $LB/libllama.so ]; then
  [ -d $LS/.git ] || git -c advice.detachedHead=false clone -q --depth 1 --branch $LT https://github.com/ggml-org/llama.cpp $LS || { say "멈춤: llama.cpp 받기"; exit 1; }
  [ "$(git -C $LS rev-parse HEAD)" = "$LC" ] || { say "멈춤: llama.cpp $LT 의 커밋이 $LC 가 아니다 — $(git -C $LS rev-parse HEAD)"; exit 1; }
  # b13075 의 ggml-cuda.cu 는 nvml.h 를 늘 포함한다(NVML 은 실행 때 dlopen — 헤더는 형 선언만). cuda13 환경에는 없어서 cuda128 환경의 nvml.h
  # 하나만 따로 폴더에 두고 포함 경로로(다른 12.8 헤더는 섞지 않는다). 첫 다시 띄움(b24b)이 여기서 멈췄다
  NI=$W/nvml-include
  [ -f $NI/nvml.h ] || { mkdir -p $NI && cp $W/cuda128/targets/x86_64-linux/include/nvml.h $NI/; } || { say "멈춤: nvml.h"; exit 1; }
  PATH=$C/bin:$PATH cmake -S $LS -B $LS/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 \
    -DCMAKE_CUDA_COMPILER=$C/bin/nvcc -DCUDAToolkit_ROOT=$C -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
    -DCMAKE_CUDA_FLAGS=-I$NI -DCMAKE_CXX_FLAGS=-I$NI \
    -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > $R/log/llama-cmake.log 2>&1 || { say "멈춤: llama.cpp cmake"; tail -20 $R/log/llama-cmake.log; exit 1; }
  t0=$(date +%s)
  PATH=$C/bin:$PATH cmake --build $LS/build --target llama ggml-cpu ggml-cuda -j 32 > $R/log/llama-build.log 2>&1 || { say "멈춤: llama.cpp 빌드"; tail -20 $R/log/llama-build.log; exit 1; }
  mkdir -p $LB
  find $LS/build -maxdepth 3 \( -name 'libllama.so*' -o -name 'libggml*.so*' \) -exec cp -P {} $LB/ \;
  echo "$LT $LC" > $LB/commit.txt
  say "  llama.cpp 빌드 $(( $(date +%s) - t0 )) 초 · $(ls $LB | tr '\n' ' ')"
fi
export LD_LIBRARY_PATH=$C/lib:$T:${LD_LIBRARY_PATH:-}
export GEULPU_LLAMA=$LB
[ -f $LB/libggml-cuda.so ] || { say "멈춤: $LB 에 libggml-cuda.so 가 없다"; ls $LB; exit 1; }

say "== 2. BF16 GGUF 둘 $(date -u +%T)"
conv() {  # conv HF폴더 출력
  local src=$1 out=$2
  [ -s $out ] && { say "  있음: $(basename $out) $(stat -c %s $out) B"; return 0; }
  local t0=$(date +%s)
  $PY $LS/convert_hf_to_gguf.py $src --outtype bf16 --outfile $out.part > $R/log/conv-$(basename $out).log 2>&1 || { say "  변환 실패 $(basename $out)"; tail -n 6 $R/log/conv-$(basename $out).log; rm -f $out.part; return 1; }
  mv $out.part $out
  say "  $(basename $out): $(stat -c %s $out) B · $(( $(date +%s) - t0 )) 초"
}
Q25OK=1; L31OK=1
conv $M/hf-Qwen2.5-7B-Instruct $FQ || Q25OK=0
conv $M/hf-Llama-3.1-8B-Instruct $FL || L31OK=0

mkmod() {  # mkmod GGUF 꼬리표 방식(exact|fast|bf16)
  local F=$1 tag=$2 mode=$3
  local O=$R/mod-new
  [ -f $O/$tag-$mode.name ] && return 0
  [ -s $O/$tag.json ] || $B/server-cuda --model-check $F > $O/$tag.json 2> $R/log/mc-$tag.err || { say "  모델 확인 실패 $tag"; cat $R/log/mc-$tag.err | head -3; return 1; }
  python3 - $B $O $tag $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, tag, mode = sys.argv[1:5]
d = json.load(open(f"{O}/{tag}.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if mode == "exact":
    extra, suf = [], ""
elif mode == "fast":
    extra, suf = ["--빠른"], "_빠른"
else:
    if not d.get("bf16_ok"):
        print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
    extra, suf = ["--빠른", "--BF16"], "_빠른_BF16"
gl, ptx = f"{O}/{name}{suf}.gl", f"{O}/{name}{suf}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
open(f"{O}/{tag}-{mode}.name", "w", encoding="utf-8").write(name + suf)
print(f"  모듈 {tag} {mode}: {name}{suf} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · {d['arch']} · bf16_ok {d.get('bf16_ok')}")
PY
}
mod() { echo $R/mod-new/$(cat $R/mod-new/$1-$2.name).ptx; }

quality() {  # quality 꼬리표 GGUF
  local tag=$1 F=$2
  [ -f $R/done/q-$tag ] && return 0
  mkmod $F $tag exact && mkmod $F $tag fast && mkmod $F $tag bf16 || return 1
  if [ $tag != q3 ] && [ ! -f $R/done/t7b-$tag ]; then           # 덤의 비트 — qwen2 · llama 의 BF16 길(B2-3 은 qwen3 만)
    local O=$R/bits/t7b-$tag; rm -rf $O; mkdir -p $O
    $B/t7b $F $(mod $tag bf16) $H1/in/t7b-q3.bin $O > $O.log 2>&1; local rc=$?
    rm -f $O/*.bin
    say "  t7b $tag bf16: rc $rc · $(tail -n 1 $O.log | cut -c1-80)"
    grep -q '모두 같음 1' $O/요약.txt 2> /dev/null && grep -q '오류칸 0' $O/요약.txt && touch $R/done/t7b-$tag
  fi
  local Q=$R/q-$tag
  mkdir -p $Q/라마
  local t0=$(date +%s)
  $PY $D/시험/품질.py 입력 $F $LB $Q/라마 --글 $R/wiki.test.raw --글 $R/wiki.test.raw@400000 --글 $R/wiki.test.raw@800000 \
      --글 $D/연구자안내.md --긴 $R/wiki.test.raw@1100000 > $R/log/q-$tag-입력.log 2>&1 || { say "  입력 실패 $tag"; tail -n 5 $R/log/q-$tag-입력.log; return 1; }
  $PY $D/시험/품질.py 라마 $F $LB $Q/라마 > $R/log/q-$tag-라마.log 2>&1 || { say "  llama.cpp 실패 $tag"; tail -n 8 $R/log/q-$tag-라마.log; return 1; }
  grep -a "llama.cpp 문맥" $R/log/q-$tag-라마.log | cut -c1-250
  local v
  for v in exact fast bf16; do
    mkdir -p $Q/$v
    $B/t7b $F $(mod $tag $v) $Q/라마/입력.bin $Q/$v --한길 > $R/log/q-$tag-$v.log 2>&1 || { say "  시험_7B --한길 실패 $tag $v"; tail -n 5 $R/log/q-$tag-$v.log; return 1; }
  done
  $PY $D/시험/품질.py 견주기 $Q/라마 $Q/exact $R/quality/품질_$tag.json W16빠른=$Q/fast BF16=$Q/bf16 > $R/quality/견주기_$tag.log 2>&1 || { say "  견주기 실패 $tag"; tail -n 8 $R/quality/견주기_$tag.log; return 1; }
  grep -E "^판정|합친|긴 창|평균" $R/quality/견주기_$tag.log | cut -c1-200
  say "  $tag: $(( $(date +%s) - t0 )) 초 · 디스크 $(du -sh $Q | cut -f1) → 지움"
  rm -rf $Q
  touch $R/done/q-$tag
}

say "== 3. 품질 B″ $(date -u +%T)"
quality q3 $F8 || say "  q3 품질 못 함"
[ $Q25OK = 1 ] && { quality q25 $FQ || say "  q25 품질 못 함"; }
[ $L31OK = 1 ] && { quality l31 $FL || say "  l31 품질 못 함"; }

say "== 4. 속도 $(date -u +%T)"
g_start() {  # g_start 방식 슬롯 문맥 기록이름
  local mode=$1 slots=$2 ctx=$3 name=$4
  setsid $B/server-cuda $F8 --ptx $(mod q3 $mode) --slots $slots --ctx $ctx --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $D/재기/H100/기다림.py $URL $PID 1800 || { say "  GeulPU 서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
}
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
  python3 $D/재기/H100/기다림.py $URL $PID 2400 || { say "  vLLM 서버가 뜨지 않음($name)"; grep -a "Error\|error:" $R/log/$name.server.log | sed 's/\x1b\[[0-9;]*m//g' | tail -n 4 | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · $(gpu)"
}
bench() {  # bench 태그 kind 방식(single|conc|conv)
  local tag=$1 kind=$2 what=$3
  local t0=$(date +%s)
  case $what in
    single) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_single --mode single --prefill 512,2048,8192 --depths 64,8192 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-single.bench.log 2>&1 ;;
    conc) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conc --mode conc --conc 1,4,8,16,32,64 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conc.bench.log 2>&1 ;;
    conv) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conv --mode conc --conc 1,4,8,16,32,64 --conc-prompt 1000 --new 200 --out $R/speed/results.jsonl --kind $kind > $R/log/$tag-conv.bench.log 2>&1 ;;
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
g_block bf16 g-bf16 || exit 3
v_block v-bi || { say "== 멈춤: vLLM 결정 모드 서버가 뜨지 않았다 — 비교를 할 수 없다"; exit 3; }
g_block fast g-w16 || exit 3
g_block bf16 g-bf16-2 || exit 3
v_block v-bi-2 || say "vLLM 결정 모드의 다시 측정을 하지 못했다"

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
