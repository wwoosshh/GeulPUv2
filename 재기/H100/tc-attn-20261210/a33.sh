#!/bin/bash
# 텐서 코어 어텐션 A3-3(판단 기준: GeulPUv2 문서/텐서코어어텐션.md 'A3-3 — 엔진 · 끝까지 비트: 판단 기준' — 짜기 전에 올림): 엔진이 계약 2.3 의
# 모듈(커널생성 --빠른 --BF16 --F16어텐션, 이름 끝 _F16A_BF16)로 Qwen3-8B BF16 을 끝에서 끝까지 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 우리 서버 · 모델 · 1단계(hv1)의 입력 · eq.py
#   1. 빌드(CPU): 가지 → bin-new. server-cuda · kernel-gen · ptx-backend(build-linux.sh) + t7b · spec-test · long-test. 글 컴파일러는 고정 판(PIN)
#   2. 모듈(Qwen3-8B BF16): BF16(…_빠른_BF16 — 견줄 것), F16A(…_빠른_F16A_BF16), F16A + wgmma(…_sm90a_빠른_F16A_BF16 — 앱의 이름 꼴)
#   3. 비트: (가) 시험_7B 다섯 길 — F16A · F16A+wgmma 모두 같음(둘의 요약도 같음), BF16 의 요약 = 87c854a2(바뀌지 않음)
#            (나) CPU 참조(시험/참조7B.py --BF16 --계열 H --F16어텐션) = F16A 의 시험_7B 로짓(경우 둘의 모든 행)
#            (다) 시험_추측(앞쪽 그룹 한도 기본 · 0 0) · 시험_긴문맥(n 2,048 · 8,192, --far 0,0) — F16A
#            (라) 서버 같은 값(1단계의 eq.py · prompts.json — 프롬프트 64 × 256 토큰): F16A 서버(슬롯 64)의 하나씩 = 동시 8 · 32 · 64 · 64 순서 섞음 ·
#                다시 띄운 뒤 동시 8
#            (마) 이름에서 _F16A 를 뺀 F16 모듈은 엔진이 받지 않는다(표시 커널과 이름이 다르다)
# 받는 것 없음(모델 · 입력은 원격 서버에 있다). ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
NEWB=feat/attn-f16-kernels
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
R=$W/tcattn-a33
H1=$W/hv1
G=$W/geul-pin
F8=$W/models/Qwen3-8B-BF16.gguf
K=$W/cache
PY=$W/vllm-venv/bin/python
PORT=44793
URL=http://127.0.0.1:$PORT
mkdir -p $R/log $R/done $R/bits $R/eq $R/in $R/mod-new
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
export OPENBLAS_CORETYPE=SKYLAKEX          # 이 서버의 numpy(OpenBLAS 0.3.20)가 CPU 를 잘못 알아 큰 fp64 곱이 틀린다(2026-11-10)
anon() { grep '^anon ' /sys/fs/cgroup/memory.stat | awk '{print int($2/1048576)}'; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say() { echo "[$(date -u +%T)] $*"; }

say "== 0. 살피기 · anon $(anon) MiB · $(gpu)"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
for f in $F8 $H1/eq.py $H1/prompts.json $H1/in/t7b-q3.bin $H1/in/long.bin $PY; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $H1/prompts.json $R/ || exit 2
cp $H1/in/t7b-q3.bin $H1/in/long.bin $R/in/ || exit 2
say "  모델 $(basename $F8) $(stat -c %s $F8) B · 입력 $(sha256sum < $R/in/t7b-q3.bin | cut -c1-12) · $(sha256sum < $R/in/long.bin | cut -c1-12)"
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) >> $R/gpu.log 2>&1 &
GPID=$!
PID=""
stop_server() {
  [ -n "$PID" ] || return 0
  kill -TERM -- -$PID 2> /dev/null; sleep 6; kill -KILL -- -$PID 2> /dev/null; wait $PID 2> /dev/null
  PID=""
  sleep 3
}
finish() { stop_server; kill $GPID 2> /dev/null; }
trap finish EXIT

say "== 1. 빌드 $(date -u +%T)"
git -C $W/GeulPUv2 fetch -q origin $NEWB || { say "멈춤: 가지 fetch"; exit 1; }
NEWC=$(git -C $W/GeulPUv2 rev-parse FETCH_HEAD)          # FETCH_HEAD 는 작업 트리마다 따로다 — 커밋 번호로
D=$R/src-new
B=$R/bin-new
if [ ! -f $B/built ] || [ "$(cat $B/commit 2> /dev/null)" != "$NEWC" ]; then
  [ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $NEWC || { say "멈춤: 작업 트리"; exit 1; }
  git -C $D checkout -q --detach -f $NEWC && git -C $D clean -qfd || { say "멈춤: checkout"; exit 1; }
  [ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$PIN" ] || { say "멈춤: 글 고정 판이 $PIN 이 아니다"; exit 1; }
  rm -rf $B; mkdir -p $B
  if [ -x $H1/bin-new/geulc ] && [ "$(cat $H1/bin-new/geulc.commit 2> /dev/null)" = "$PIN" ]; then cp $H1/bin-new/geulc $B/geulc; echo $PIN > $B/geulc.commit; fi
  bash $D/build-linux.sh $G $B > $R/log/build.log 2>&1 || { say "멈춤: 빌드"; tail -n 8 $R/log/build.log; exit 1; }
  for p in 시험_7B:t7b 시험_추측:spec-test 시험_긴문맥:long-test; do
    ( cd $D && GEUL_ROOT=$G $B/geulc 엔진/${p%%:*}.gl -o $B/${p##*:} ) > $R/log/build-${p##*:}.log 2>&1 || { say "멈춤: 빌드 ${p##*:}"; tail -n 5 $R/log/build-${p##*:}.log; exit 1; }
  done
  echo $NEWC > $B/commit
  echo "$(git -C $D log --oneline -1 | cut -c1-90)" > $B/built
fi
say "  $(cat $B/built)"

say "== 2. 모듈 $(date -u +%T)"
mkmod() {  # mkmod 방식(bf16 | f16a | f16awg)
  local mode=$1 O=$R/mod-new
  [ -f $O/q3-$mode.name ] && return 0
  [ -s $O/q3.json ] || $B/server-cuda --model-check $F8 > $O/q3.json 2> $R/log/mc.err || { say "  모델 확인 실패"; return 1; }
  python3 - $B $O $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, mode = sys.argv[1:4]
d = json.load(open(f"{O}/q3.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if not d.get("bf16_ok"):
    print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
extra, stem, tail = ["--빠른", "--BF16"], name, "_빠른_BF16"
if mode in ("f16a", "f16awg"):
    extra, tail = extra + ["--F16어텐션"], "_빠른_F16A_BF16"
if mode == "f16awg":
    extra, stem = extra + ["--wgmma"], name + "_sm90a"       # 앱(앱/일.gl)과 같은 이름 꼴 — 엔진이 읽는 끝은 _F16A_BF16
gl, ptx = f"{O}/{stem}{tail}.gl", f"{O}/{stem}{tail}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
open(f"{O}/q3-{mode}.name", "w", encoding="utf-8").write(stem + tail)
print(f"  모듈 {mode}: {stem}{tail} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB")
PY
}
mod() { echo $R/mod-new/$(cat $R/mod-new/q3-$1.name).ptx; }
mkmod bf16 && mkmod f16a && mkmod f16awg || exit 1
SYM=$(python3 -c 'print("_G" + "F16어텐션표시".encode().hex())')
for m in bf16 f16a f16awg; do
  say "  $m: $(sha256sum < $(mod $m) | cut -c1-16) · f16 mma $(grep -c 'm16n8k16.row.col.f32.f16.f16.f32' $(mod $m)) · 표시 커널 $(grep -c "entry $SYM" $(mod $m)) · $(grep -m1 '^\.target' $(mod $m))"
done

say "== 3가. 비트 — 시험_7B 다섯 실행 경로 $(date -u +%T)"
run7() {  # run7 방식 [남김]
  local mode=$1 keep=${2:-}
  local O=$R/bits/t7b-$mode
  [ -f $R/done/t7b-$mode ] && return 0
  rm -rf $O; mkdir -p $O
  local t0=$(date +%s)
  $B/t7b $F8 $(mod $mode) $R/in/t7b-q3.bin $O > $O.log 2>&1
  local rc=$?
  [ -z "$keep" ] && rm -f $O/*.bin
  say "  t7b $mode: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O.log | cut -c1-80)"
  [ $rc -eq 0 ] && touch $R/done/t7b-$mode
}
bits_ok=1
run7 bf16
run7 f16a keep
run7 f16awg
for m in f16a f16awg; do
  grep -q '모두 같음 1' $R/bits/t7b-$m/요약.txt 2> /dev/null && grep -q '오류칸 0' $R/bits/t7b-$m/요약.txt || { say "  $m: 다섯 길이 모두 같지 않다"; bits_ok=0; }
done
grep -E "^경우" $R/bits/t7b-f16a.log | cut -c1-170
hb=$(sha256sum < $R/bits/t7b-bf16/요약.txt 2> /dev/null | cut -c1-16)
ha=$(sha256sum < $R/bits/t7b-f16a/요약.txt 2> /dev/null | cut -c1-16)
hw=$(sha256sum < $R/bits/t7b-f16awg/요약.txt 2> /dev/null | cut -c1-16)
say "  요약: BF16 $hb ($([ "${hb:0:8}" = 87c854a2 ] && echo '= 87c854a2 — 바뀌지 않음' || echo '87c854a2 와 다름')) · F16A $ha · F16A+wgmma $hw ($([ -n "$ha" ] && [ "$ha" = "$hw" ] && echo 같음 || echo 다름))"
[ "${hb:0:8}" = 87c854a2 ] && [ -n "$ha" ] && [ "$ha" = "$hw" ] || bits_ok=0

say "== 3나. 비트 — CPU 참조(참조7B --BF16 --계열 H --F16어텐션) $(date -u +%T) · anon $(anon) MiB"
if [ ! -f $R/done/ref-f16a ]; then
  t0=$(date +%s)
  $PY $D/시험/참조7B.py $F8 $R/bits/t7b-f16a $R/bits/ref-f16a.json --BF16 --계열 H --F16어텐션 --일꾼 24 > $R/log/ref-f16a.log 2>&1; rc=$?
  say "  참조: rc $rc · $(( $(date +%s) - t0 )) 초 · anon $(anon) MiB"
  grep -E "^경우|^모두 0|^자체시험" $R/log/ref-f16a.log | cut -c1-170
  grep -q "^모두 0: True" $R/log/ref-f16a.log && touch $R/done/ref-f16a || bits_ok=0
fi
rm -f $R/bits/t7b-f16a/*_로짓.bin

say "== 3다. 비트 — 시험_추측 · 시험_긴문맥(F16A) $(date -u +%T)"
P=$(mod f16a)
for far in default zero; do
  nm=spec-f16a-$far
  [ -f $R/done/$nm ] && continue
  args=""; [ $far = zero ] && args="--far 0 0"
  $B/spec-test $F8 $P $R/in/long.bin $args > $R/bits/$nm.log 2>&1; rc=$?
  say "  시험_추측 앞쪽 그룹 $far: rc $rc · $(tail -n 1 $R/bits/$nm.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/$nm || bits_ok=0
done
if [ ! -f $R/done/long-f16a ]; then
  $B/long-test $F8 $P $R/in/long.bin 9216 2048,8192 --far 0,0 > $R/bits/long-f16a.log 2>&1; rc=$?
  say "  시험_긴문맥(--far 0,0): rc $rc · $(tail -n 1 $R/bits/long-f16a.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/long-f16a || bits_ok=0
fi

g_start() {  # g_start 방식 슬롯 문맥 기록이름
  local mode=$1 slots=$2 ctx=$3 name=$4
  setsid $B/server-cuda $F8 --ptx $(mod $mode) --slots $slots --ctx $ctx --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $D/재기/H100/기다림.py $URL $PID 1800 || { say "  서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
}

say "== 3라. 비트 — 서버의 같은 값(eq.py, F16A) $(date -u +%T)"
E=$R/eq
if [ ! -f $R/done/eq-f16a ]; then
  g_start f16a 64 2048 eq-f16a || exit 3
  for spec in "alone|1|" "c8|8|" "c32|32|" "c64|64|" "c64s|64|--shuffle 7"; do
    IFS='|' read -r nm c ex <<< "$spec"
    python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/f16a-$nm.json --conc $c $ex >> $R/log/eq-f16a.log 2>&1 || say "  $nm 실패"
  done
  stop_server
  g_start f16a 64 2048 eq-f16a-2 || exit 3
  python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/f16a-restart.json --conc 8 >> $R/log/eq-f16a.log 2>&1 || say "  다시 띄움 실패"
  stop_server
  python3 $R/eq.py compare $E/f16a-alone.json $E/f16a-c8.json $E/f16a-c32.json $E/f16a-c64.json $E/f16a-c64s.json $E/f16a-restart.json > $E/f16a-compare.txt 2>&1
  cat $E/f16a-compare.txt | cut -c1-160
  touch $R/done/eq-f16a
fi

say "== 3마. 이름과 표시가 다른 모듈 $(date -u +%T)"
NEG=$R/mod-new/neg_빠른_BF16.ptx
cp $(mod f16a) $NEG
$B/t7b $F8 $NEG $R/in/t7b-q3.bin $R/bits/neg > $R/bits/neg.log 2>&1; rc=$?
say "  F16 모듈을 이름 끝 _빠른_BF16 으로: rc $rc · $(grep -m1 '어텐션 계약이 이름과 다르다' $R/bits/neg.log | cut -c1-120)"
[ $rc -ne 0 ] && grep -q '어텐션 계약이 이름과 다르다' $R/bits/neg.log || bits_ok=0
rm -f $NEG; rm -rf $R/bits/neg

say "== 끝 · 비트 모두 통과: $([ $bits_ok = 1 ] && echo 예 || echo 아니오) · $(gpu)"
