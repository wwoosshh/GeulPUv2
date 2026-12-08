#!/bin/bash
# BF16 행렬곱 B2-3(판단 기준: GeulPUv2 문서/BF16행렬곱.md 'B2-3 — 판단 기준' — 측정 전에 올림): 엔진이 --BF16 모듈(이름 끝 _BF16)로 Qwen3-8B BF16 을
# 끝에서 끝까지 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 우리 서버 · 모델 · 1단계(hv1)의 입력 · eq.py — 있으면/없으면 멈춘다
#   1. 빌드(CPU): main(MAINC) → bin-main, 가지(받은 머리) → bin-new. server-cuda · kernel-gen · ptx-backend(build-linux.sh) + t7b(시험_7B) ·
#      jaegi-step(재기_걸음) · spec-test(시험_추측) · long-test(시험_긴문맥). 글 컴파일러는 고정 판(PIN)
#   2. 모듈(Qwen3-8B BF16): main 정밀(--먼) · 빠른(--빠른), 새 정밀 · 빠른 · BF16(--빠른 --BF16 — 이름 끝 _빠른_BF16, 모델 확인의 bf16_ok)
#   3. 비트: (a) 시험_7B 다섯 길 — 새 BF16 은 모두 같음, 새 정밀 · 빠른의 요약 = main 의 요약
#            (b) CPU 참조(시험/참조7B.py --BF16 --계열 H) = 새 BF16 의 시험_7B 로짓(경우 둘의 모든 행)
#            (c) 시험_추측(앞쪽 그룹 한도 기본 · 0 0) · 시험_긴문맥(n 2,048 · 8,192, --far 0,0) — 새 BF16
#            (d) 서버 같은 값(1단계의 eq.py · prompts.json — 프롬프트 64 × 256 토큰): 새 BF16 서버(슬롯 64)의 하나씩 = 동시 8 · 32 · 64 ·
#                64 순서 섞음 · 다시 띄운 뒤 동시 8
#   4. 속도(같은 카드, 번갈아 두 번): 재기_걸음 행 1 · 8 · 16 · 32 · 64(깊이 640) — 새 빠른 · 새 BF16, 서버 한 요청의 프롬프트 2,048 · 8,192
# 받는 것 없음(모델 · 입력은 원격 서버에 있다). ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
MAINC=30a0a3aad4492627bb4eacecfcc1df73e2c5c795
NEWB=perf/wgmma-epilogue-probe
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
R=$W/bf16b23
H1=$W/hv1
G=$W/geul-pin
F8=$W/models/Qwen3-8B-BF16.gguf
K=$W/cache
PY=$W/vllm-venv/bin/python
PORT=44792
URL=http://127.0.0.1:$PORT
mkdir -p $R/log $R/done $R/bits $R/step $R/speed $R/eq $R/in $R/mod-main $R/mod-new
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
git -C $W/GeulPUv2 fetch -q origin main || { say "멈춤: main fetch"; exit 1; }
git -C $W/GeulPUv2 cat-file -e $MAINC || { say "멈춤: main $MAINC 이 없다"; exit 1; }
build_one() {  # build_one 이름 커밋
  local n=$1 c=$2
  local D=$R/src-$n B=$R/bin-$n
  [ -f $B/built ] && [ "$(cat $B/commit 2> /dev/null)" = "$c" ] && { say "  $n: $(cat $B/built)"; return 0; }
  [ -d $D ] || git -C $W/GeulPUv2 worktree add -q --detach $D $c || return 1
  git -C $D checkout -q --detach -f $c && git -C $D clean -qfd || return 1
  [ "$(tr -d '[:space:]' < $D/시험/글저장소커밋.txt)" = "$PIN" ] || { say "  $n: 글 고정 판이 $PIN 이 아니다"; return 1; }
  rm -rf $B; mkdir -p $B
  if [ -x $H1/bin-new/geulc ] && [ "$(cat $H1/bin-new/geulc.commit 2> /dev/null)" = "$PIN" ]; then cp $H1/bin-new/geulc $B/geulc; echo $PIN > $B/geulc.commit; fi
  bash $D/build-linux.sh $G $B > $R/log/build-$n.log 2>&1 || { say "  빌드 실패 $n"; tail -n 8 $R/log/build-$n.log; return 1; }
  local p
  for p in 시험_7B:t7b 재기_걸음:jaegi-step 시험_추측:spec-test 시험_긴문맥:long-test; do
    ( cd $D && GEUL_ROOT=$G $B/geulc 엔진/${p%%:*}.gl -o $B/${p##*:} ) > $R/log/build-$n-${p##*:}.log 2>&1 || { say "  빌드 실패 $n ${p##*:}"; tail -n 5 $R/log/build-$n-${p##*:}.log; return 1; }
  done
  echo $c > $B/commit
  echo "$(git -C $D log --oneline -1 | cut -c1-90)" > $B/built
  say "  $n: $(cat $B/built)"
}
build_one main $MAINC || exit 1
build_one new $NEWC || exit 1

say "== 2. 모듈 $(date -u +%T)"
mkmod() {  # mkmod 빌드 꼬리표 방식(exact|fast|bf16)
  local b=$1 tag=$2 mode=$3
  local B=$R/bin-$b O=$R/mod-$b
  [ -f $O/$tag-$mode.name ] && return 0
  [ -s $O/$tag.json ] || $B/server-cuda --model-check $F8 > $O/$tag.json 2> $R/log/mc-$b-$tag.err || { say "  모델 확인 실패 $b $tag"; return 1; }
  python3 - $B $O $tag $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, tag, mode = sys.argv[1:5]
d = json.load(open(f"{O}/{tag}.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if mode == "exact":
    extra, suf = (["--먼"], "_먼") if d.get("far_ok") else ([], "")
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
open(f"{O}/{tag}-{mode}.name", "w", encoding="utf-8").write(name + suf)
print(f"  모듈 {os.path.basename(O)} {tag} {mode}: {name}{suf} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · bf16_ok {d.get('bf16_ok')}")
PY
}
mod() { echo $R/mod-$1/$(cat $R/mod-$1/$2-$3.name).ptx; }
mkmod main q3 exact && mkmod main q3 fast && mkmod new q3 exact && mkmod new q3 fast && mkmod new q3 bf16 || exit 1
for m in exact fast; do
  a=$(sha256sum < $(mod main q3 $m) | cut -c1-16); n=$(sha256sum < $(mod new q3 $m) | cut -c1-16)
  say "  모듈 $m: main $a · 새 $n · $([ $a = $n ] && echo 같음 || echo 다름)"
done
say "  모듈 bf16: $(sha256sum < $(mod new q3 bf16) | cut -c1-16) · $(cat $R/mod-new/q3-bf16.name) · bf16 mma $(grep -c 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32' $(mod new q3 bf16))"

say "== 3a. 비트 — 시험_7B 다섯 실행 경로 $(date -u +%T)"
run7() {  # run7 빌드 방식 [남김]
  local b=$1 mode=$2 keep=${3:-}
  local O=$R/bits/t7b-$b-$mode
  [ -f $R/done/t7b-$b-$mode ] && return 0
  rm -rf $O; mkdir -p $O
  local t0=$(date +%s)
  $R/bin-$b/t7b $F8 $(mod $b q3 $mode) $R/in/t7b-q3.bin $O > $O.log 2>&1
  local rc=$?
  [ -z "$keep" ] && rm -f $O/*.bin
  say "  t7b $b $mode: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O.log | cut -c1-80)"
  [ $rc -eq 0 ] && touch $R/done/t7b-$b-$mode
}
bits_ok=1
run7 new bf16 keep
grep -q '모두 같음 1' $R/bits/t7b-new-bf16/요약.txt 2> /dev/null && grep -q '오류칸 0' $R/bits/t7b-new-bf16/요약.txt || { say "  BF16: 다섯 길이 모두 같지 않다"; bits_ok=0; }
grep -E "^경우" $R/bits/t7b-new-bf16.log | cut -c1-170
for m in exact fast; do
  run7 main $m; run7 new $m
  a=$(sha256sum < $R/bits/t7b-main-$m/요약.txt 2> /dev/null | cut -c1-64); n=$(sha256sum < $R/bits/t7b-new-$m/요약.txt 2> /dev/null | cut -c1-64)
  say "  $m: 요약 main ${a:0:16} · 새 ${n:0:16} · $([ -n "$a" ] && [ "$a" = "$n" ] && echo 같음 || echo 다름)"
  [ -n "$a" ] && [ "$a" = "$n" ] || bits_ok=0
done

say "== 3b. 비트 — CPU 참조(참조7B --BF16 --계열 H) $(date -u +%T) · anon $(anon) MiB"
if [ ! -f $R/done/ref-bf16 ]; then
  t0=$(date +%s)
  $PY $R/src-new/시험/참조7B.py $F8 $R/bits/t7b-new-bf16 $R/bits/ref-bf16.json --BF16 --계열 H --일꾼 24 > $R/log/ref-bf16.log 2>&1; rc=$?
  say "  참조: rc $rc · $(( $(date +%s) - t0 )) 초 · anon $(anon) MiB"
  grep -E "^경우|^모두 0|^자체시험" $R/log/ref-bf16.log | cut -c1-170
  grep -q "^모두 0: True" $R/log/ref-bf16.log && touch $R/done/ref-bf16 || bits_ok=0
fi
rm -f $R/bits/t7b-new-bf16/*_로짓.bin

say "== 3c. 비트 — 시험_추측 · 시험_긴문맥(새 BF16) $(date -u +%T)"
P=$(mod new q3 bf16)
for far in default zero; do
  nm=spec-bf16-$far
  [ -f $R/done/$nm ] && continue
  args=""; [ $far = zero ] && args="--far 0 0"
  $R/bin-new/spec-test $F8 $P $R/in/long.bin $args > $R/bits/$nm.log 2>&1; rc=$?
  say "  시험_추측 앞쪽 그룹 $far: rc $rc · $(tail -n 1 $R/bits/$nm.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/$nm || bits_ok=0
done
if [ ! -f $R/done/long-bf16 ]; then
  $R/bin-new/long-test $F8 $P $R/in/long.bin 9216 2048,8192 --far 0,0 > $R/bits/long-bf16.log 2>&1; rc=$?
  say "  시험_긴문맥(--far 0,0): rc $rc · $(tail -n 1 $R/bits/long-bf16.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/long-bf16 || bits_ok=0
fi

g_start() {  # g_start 방식 슬롯 문맥 기록이름
  local mode=$1 slots=$2 ctx=$3 name=$4
  setsid $R/bin-new/server-cuda $F8 --ptx $(mod new q3 $mode) --slots $slots --ctx $ctx --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $R/src-new/재기/H100/기다림.py $URL $PID 1800 || { say "  서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
}

say "== 3d. 비트 — 서버의 같은 값(eq.py, 새 BF16) $(date -u +%T)"
E=$R/eq
if [ ! -f $R/done/eq-bf16 ]; then
  g_start bf16 64 2048 eq-bf16 || exit 3
  for spec in "alone|1|" "c8|8|" "c32|32|" "c64|64|" "c64s|64|--shuffle 7"; do
    IFS='|' read -r nm c ex <<< "$spec"
    python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/bf16-$nm.json --conc $c $ex >> $R/log/eq-bf16.log 2>&1 || say "  $nm 실패"
  done
  stop_server
  g_start bf16 64 2048 eq-bf16-2 || exit 3
  python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts.json --out $E/bf16-restart.json --conc 8 >> $R/log/eq-bf16.log 2>&1 || say "  다시 띄움 실패"
  stop_server
  python3 $R/eq.py compare $E/bf16-alone.json $E/bf16-c8.json $E/bf16-c32.json $E/bf16-c64.json $E/bf16-c64s.json $E/bf16-restart.json > $E/bf16-compare.txt 2>&1
  cat $E/bf16-compare.txt | cut -c1-160
  touch $R/done/eq-bf16
fi
[ $bits_ok = 1 ] || say "== 비트에서 못 미침이 있다 — 속도는 기록으로만 잰다"

say "== 4. 속도 — 새 빠른 · 새 BF16, 번갈아 두 번 $(date -u +%T)"
step() {  # step 방식 회
  local mode=$1 k=$2
  local out=$R/step/q3-$mode-$k.txt
  [ -f $R/done/step-$mode-$k ] && return 0
  $R/bin-new/jaegi-step $F8 $(mod new q3 $mode) $R/in/long.bin 1024 --깊이 640 --행 1,8,16,32,64 --distinct-slots --번 10 > $out 2>&1; local rc=$?
  say "  걸음 $mode $k: rc $rc · $(gpu)"; grep -E "^깊이" $out | sed -E 's/ · 띄움 합.*//'
  [ $rc -eq 0 ] && touch $R/done/step-$mode-$k
}
single() {  # single 방식 회
  local mode=$1 k=$2
  [ -f $R/done/single-$mode-$k ] && return 0
  g_start $mode 1 16384 single-$mode-$k || return 3
  python3 $R/src-new/재기/H100/요청.py --url $URL --tag q3_${mode}_$k --mode single --prefill 2048,8192 --depths 64 --out $R/speed/results.jsonl > $R/log/single-$mode-$k.log 2>&1 || say "  측정 실패 single $mode $k"
  stop_server
  say "  한 요청 $mode $k: $(grep -c . $R/speed/results.jsonl) 줄 · $(gpu)"
  touch $R/done/single-$mode-$k
}
for k in 1 2; do
  step fast $k; step bf16 $k
  single fast $k; single bf16 $k
done
tail -n 12 $R/speed/results.jsonl | cut -c1-200

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu) · 비트 $([ $bits_ok = 1 ] && echo 통과 || echo 못미침)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
