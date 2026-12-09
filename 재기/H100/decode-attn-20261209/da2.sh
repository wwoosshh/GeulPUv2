#!/bin/bash
# 대용량처리 '2단계 앞 — 어텐션 커널을 행 수로 고르기'(판단 기준: GeulPUv2 문서/대용량처리.md — 측정 전에 올림): 빠른 모듈의
# 정수조각어텐션넷표4(SM 마다 블록 4 판)를 표 스텝의 행이 R 이상일 때 쓴다 — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 서버 · 모델 · 1단계(hv1)의 입력 · eq.py · vLLM 환경 — 없으면 멈춘다
#   1. 빌드: 가지 머리 → bin-new(server-cuda · kernel-gen · ptx-backend + t7b · jaegi-step · spec-test · long-test)
#   2. 모듈: Qwen3-8B BF16(--빠른 --BF16) · Qwen2.5-7B Q4_K_M(앱의 기본 빠른 모듈 — --빠른 --KV8 --F2), 생성기 그대로(블록 4 판이 들었다)
#   3. 고르기(재기_걸음 --distinct-slots, 병합은 기본 k 1): --attn-rows 0(늘 블록 2 판) · 1(늘 블록 4 판) — BF16 깊이 640,2048(행 1 … 64) ·
#      8192(행 1 … 16), Q4_K_M 깊이 640,2048(행 1 … 64). → pick.json(R*)
#   4. 비트: 시험_7B(BF16 --attn-rows 0 · 1, Q4_K_M --attn-rows 1 — 앞 작업 da1 의 요약과 같아야 한다), 시험_긴문맥(--attn-rows 1) · 시험_추측,
#      서버의 같은 값(새 설정의 하나씩 · 동시 8 · 32 · 64 · 순서 섞음 · 다시 띄운 뒤 동시 8, 기준 설정의 하나씩)
#   5. 속도(같은 카드, 번갈아): 새(--attn-rows R*) → vLLM 결정 모드 → 기준(--attn-rows 0) → 새 → vLLM. 한 요청 · 동시(512 + 256) ·
#      동시(1,000 + 200), 재기/H100/요청.py. GPU 클럭 · 전력을 2 초마다
# 받는 것 없음. ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
NEWB=perf/decode-attn-rows
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
Q3SUM=87c854a22b117c89                     # da1 의 시험_7B 요약(sha256 앞 16) — Qwen3-8B BF16
Q25SUM=021a81f1dae36f59                    # da1 · 1단계의 시험_7B 요약 — Qwen2.5-7B Q4_K_M 빠른(F2 · 8비트 KV)
W=~/geulpu-woo
R=$W/dattn2
H1=$W/hv1
G=$W/geul-pin
M=$W/models
F8=$M/Qwen3-8B-BF16.gguf
H8=$M/Qwen3-8B
Q25=$(ls $M/*.gguf 2> /dev/null | grep -i 'qwen2.5-7b' | grep -i 'q4_k_m' | head -1)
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
[ -n "$Q25" ] || { say "멈춤: $M 에 Qwen2.5-7B Q4_K_M GGUF 가 없다"; exit 2; }
for f in $F8 $Q25 $H8/config.json $H1/eq.py $H1/prompts.json $H1/in/t7b-q3.bin $H1/in/long.bin $PY $C/bin/nvcc; do
  [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }
done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $H1/prompts.json $R/ || exit 2
cp $H1/in/t7b-q3.bin $H1/in/long.bin $R/in/ || exit 2
say "  모델 $(basename $F8) $(stat -c %s $F8) B · $(basename $Q25) $(stat -c %s $Q25) B · vLLM $($PY -c 'import importlib.metadata as m; print(m.version("vllm"))' 2>&1 | tail -n 1)"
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
mkmod() {  # mkmod 모델꼬리표 gguf 방식(bf16|kq)
  local tag=$1 F=$2 mode=$3
  local O=$R/mod
  mkdir -p $O
  [ -f $O/$tag-$mode.name ] && return 0
  [ -s $O/$tag.json ] || $B/server-cuda --model-check $F > $O/$tag.json 2> $R/log/mc-$tag.err || { say "  모델 확인 실패 $tag"; return 1; }
  python3 - $B $O $tag $mode <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, tag, mode = sys.argv[1:5]
d = json.load(open(f"{O}/{tag}.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if mode == "bf16":
    if not d.get("bf16_ok"):
        print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
    extra, suf = ["--빠른", "--BF16"], "_빠른_BF16"
else:
    if not (d.get("kv8_ok") and d.get("fast_attention_ok")):
        print(f"kv8_ok · fast_attention_ok 가 참이 아니다: {d.get('kv8_ok')} · {d.get('fast_attention_ok')}"); sys.exit(1)
    fa = "F2B" if d.get("f2b") else "F2"
    extra, suf = ["--빠른", "--KV8", f"--{fa}"], f"_빠른_{fa}_KV8"
gl, ptx = f"{O}/{name}{suf}.gl", f"{O}/{name}{suf}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
n4 = open(gl, encoding="utf-8").read().count("(* 실행한도 정수조각어텐션넷표4 128 4 *)")
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
if n4 != 1:
    print(f"블록 4 판이 {n4} 개다"); sys.exit(1)
open(f"{O}/{tag}-{mode}.name", "w", encoding="utf-8").write(name + suf)
print(f"  모듈 {tag} {mode}: {name}{suf} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · 블록 4 판 있음")
PY
}
mod() { echo $R/mod/$(cat $R/mod/$1-$2.name).ptx; }      # mod 모델꼬리표 방식
mkmod q3 $F8 bf16 && mkmod q25 $Q25 kq || exit 1
say "  BF16 $(sha256sum < $(mod q3 bf16) | cut -c1-16) · Q4_K_M $(sha256sum < $(mod q25 kq) | cut -c1-16)"

say "== 3. 고르기 — 재기_걸음 $(date -u +%T)"
stepm() {  # stepm 태그 모듈 gguf 최대길이 깊이들 행들 R
  local tag=$1 P=$2 F=$3 L=$4 dep=$5 rows=$6 ar=$7
  local out=$R/step/$tag.txt
  [ -f $R/done/step-$tag ] && return 0
  local t0=$(date +%s)
  $B/jaegi-step $F $P $R/in/long.bin $L --깊이 $dep --행 $rows --distinct-slots --번 10 --attn-rows $ar > $out 2>&1; local rc=$?
  say "  걸음 $tag: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu) · $(grep -m1 '^엔진:' $out | grep -o '어텐션 블록 4 판.*')"
  grep -E "^깊이" $out | sed -E 's/ · 띄움 합.*//' | cut -c1-80
  [ $rc -eq 0 ] && touch $R/done/step-$tag
}
RA=1,2,4,8,16,32,64
RB=1,2,4,8,16
for ar in 0 1; do
  stepm q3-r$ar-A $(mod q3 bf16) $F8 2112 640,2048 $RA $ar
  stepm q3-r$ar-B $(mod q3 bf16) $F8 8256 8192 $RB $ar
  stepm q25-r$ar-A $(mod q25 kq) $Q25 2112 640,2048 $RA $ar
done
python3 - $R <<'PY' > $R/step/pick.txt 2>&1
import json, os, re, sys
R = sys.argv[1]
def 읽기(p):
    표, 지금 = {}, None
    if not os.path.exists(p):
        return 표
    for 줄 in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"깊이 (\d+) 행 (\d+) 그래프 ms ([\d.]+)", 줄)
        if m:
            지금 = (int(m[1]), int(m[2])); 표[지금] = {"graph": float(m[3]), "k": {}}
            continue
        m = re.match(r"\s+([\d.]+) ms \(\s*\d+\) (\S+)", 줄)
        if m and 지금:
            표[지금]["k"][m[2]] = float(m[1])
    return 표
측 = {}
for 모 in ("q3", "q25"):
    for ar in (0, 1):
        t = 읽기(f"{R}/step/{모}-r{ar}-A.txt")
        t.update(읽기(f"{R}/step/{모}-r{ar}-B.txt"))
        측[(모, ar)] = t
A2, A4 = "정수조각어텐션넷표", "정수조각어텐션넷표4"
# R*: 후보 R 마다 규칙(B ≥ R 이면 블록 4 판, R 0 은 늘 블록 2 판)이 고른 판의 걸음 ÷ 두 판 가운데 빠른 것 − 1(손해) —
# 가장 큰 손해가 가장 작은 R(같으면 손해의 합, 그것도 같으면 큰 R)
점 = []
print("늘 블록 4 판 ÷ 늘 블록 2 판 — 걸음(그래프) · [어텐션 커널]")
for 모 in ("q3", "q25"):
    a, b = 측[(모, 0)], 측[(모, 1)]
    for d in sorted({k[0] for k in a} & {k[0] for k in b}):
        행들 = sorted(r for (dd, r) in a if dd == d and (dd, r) in b)
        print(f"  {모} 깊이 {d}: " + " · ".join(
            f"행 {r} {b[(d, r)]['graph'] / a[(d, r)]['graph']:.3f} [{b[(d, r)]['k'].get(A4, 0) / max(a[(d, r)]['k'].get(A2, 1e-9), 1e-9):.3f}]" for r in 행들))
        for r in 행들:
            점.append((모, d, r, a[(d, r)]["graph"], b[(d, r)]["graph"]))
손해표 = {}
for R_ in (0, 2, 4, 8, 16):
    손 = [((t4 if (R_ > 0 and r >= R_) else t2) / min(t2, t4) - 1) for 모, d, r, t2, t4 in 점]
    손해표[R_] = (max(손) if 손 else 0.0, sum(손))
    print(f"  R {R_}: 가장 큰 손해 {손해표[R_][0] * 100:.2f} % · 손해의 합 {손해표[R_][1] * 100:.2f} %")
Rstar = min(손해표, key=lambda x: (round(손해표[x][0], 4), round(손해표[x][1], 4), -x)) if 점 else 0
# E1: q3 행 64 · 깊이 640 과 2,048 — 블록 4 판의 어텐션 커널 ÷ 블록 2 판 ≤ 0.90
E1 = {}
for d in (640, 2048):
    a, b = 측[("q3", 0)].get((d, 64)), 측[("q3", 1)].get((d, 64))
    if a and b and A2 in a["k"] and A4 in b["k"]:
        E1[d] = b["k"][A4] / a["k"][A2]
        print(f"E1 깊이 {d} 행 64: {a['k'][A2]:.3f} → {b['k'][A4]:.3f} ms · {E1[d]:.3f}")
결과 = {"Rstar": Rstar, "loss": {str(k): v for k, v in 손해표.items()}, "E1": E1}
print("pick", json.dumps(결과, ensure_ascii=False))
json.dump(결과, open(f"{R}/step/pick.json", "w"), ensure_ascii=False)
PY
cat $R/step/pick.txt
[ -s $R/step/pick.json ] || { say "멈춤: 고르기 결과가 없다"; exit 1; }
RS=$(python3 -c "import json; print(json.load(open('$R/step/pick.json'))['Rstar'])")
say "  고름: 블록 4 판의 행 R* = $RS"

say "== 4a. 비트 — 시험_7B 다섯 실행 경로 $(date -u +%T)"
run7() {  # run7 태그 gguf 모듈 [시험_7B 인자…]
  local tag=$1 F=$2 P=$3; shift 3
  local O=$R/bits/t7b-$tag
  [ -f $R/done/t7b-$tag ] && return 0
  rm -rf $O; mkdir -p $O
  local t0=$(date +%s)
  $B/t7b $F $P $R/in/t7b-q3.bin $O "$@" > $O.log 2>&1
  local rc=$?
  rm -f $O/*.bin
  say "  t7b $tag: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O.log | cut -c1-80)"
  [ $rc -eq 0 ] && grep -q '모두 같음 1' $O/요약.txt 2> /dev/null && grep -q '오류칸 0' $O/요약.txt && touch $R/done/t7b-$tag
}
bits_ok=1
요약() { sha256sum < $R/bits/t7b-$1/요약.txt 2> /dev/null | cut -c1-16; }
run7 q3-r0 $F8 $(mod q3 bf16) --attn-rows 0
run7 q3-r1 $F8 $(mod q3 bf16) --attn-rows 1
run7 q25-r1 $Q25 $(mod q25 kq) --attn-rows 1
a=$(요약 q3-r0); b=$(요약 q3-r1); c=$(요약 q25-r1)
say "  BF16 요약: 블록 2 판 $a · 블록 4 판 $b · da1 $Q3SUM · $([ "$a" = $Q3SUM ] && [ "$b" = $Q3SUM ] && echo 같음 || echo 다름)"
say "  Q4_K_M 요약: 블록 4 판 $c · da1 $Q25SUM · $([ "$c" = $Q25SUM ] && echo 같음 || echo 다름)"
[ "$a" = $Q3SUM ] && [ "$b" = $Q3SUM ] && [ "$c" = $Q25SUM ] || bits_ok=0
for t in q3-r0 q3-r1 q25-r1; do [ -f $R/done/t7b-$t ] || bits_ok=0; done

say "== 4b. 비트 — 시험_긴문맥 · 시험_추측 $(date -u +%T)"
P=$(mod q3 bf16)
if [ ! -f $R/done/long ]; then
  $B/long-test $F8 $P $R/in/long.bin 9216 2048,8192 --attn-rows 1 > $R/bits/long.log 2>&1; rc=$?
  say "  시험_긴문맥(--attn-rows 1): rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-110)"
  [ $rc -eq 0 ] && grep -q "다른 경우 0" $R/bits/long.log && touch $R/done/long || bits_ok=0
fi
if [ ! -f $R/done/spec ]; then
  $B/spec-test $F8 $P $R/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
  say "  시험_추측(행 4 이상은 블록 4 판 — 기본): rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/spec || bits_ok=0
fi

g_start() {  # g_start 설정(new|base) 슬롯 문맥 기록이름
  local set=$1 slots=$2 ctx=$3 name=$4
  local ar=$RS
  [ $set = base ] && ar=0
  setsid $B/server-cuda $F8 --ptx $(mod q3 bf16) --slots $slots --ctx $ctx --port $PORT --name m --no-spec --attn-rows $ar > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $R/src-new/재기/H100/기다림.py $URL $PID 1800 || { say "  GeulPU 서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · $set(블록 4 판 행 $ar) · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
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
if [ "$RS" = 0 ]; then
  say "  고른 R 이 0(늘 블록 2 판 — 기준과 같다) — 속도의 견줌을 하지 않는다"
  exit 0
fi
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
g_block() {  # g_block 설정 태그
  local set=$1 tag=$2
  [ -f $R/done/$tag ] && { say "  $tag 건너뜀"; return 0; }
  say "######## GeulPU $set ($tag) $(date -u +%T)"
  g_start $set 1 16384 $tag-single || return 3
  bench $tag geulpu single
  stop_server
  g_start $set 64 1280 $tag-conc || return 3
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

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu) · 비트 $([ $bits_ok = 1 ] && echo 통과 || echo 못미침) · R* $RS"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
