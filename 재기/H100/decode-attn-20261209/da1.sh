#!/bin/bash
# 대용량처리 '2단계 앞 — 행이 많은 생성 걸음의 어텐션'(판단 기준: GeulPUv2 문서/대용량처리.md — 측정 전에 올림): 표 스텝의 병합 판 고르기
# (--narrow-merge)와 정수조각어텐션넷표 의 실행 한도(SM 마다 블록 2 · 3 · 4) — 원격 서버의 H100(NVL MIG 3g.47gb, 계정 a.gordillo).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 서버 · 모델 · 1단계(hv1)의 입력 · eq.py · vLLM 환경 — 없으면 멈춘다
#   1. 빌드: main(MAINC) → bin-main, 가지 머리 → bin-new(server-cuda · kernel-gen · ptx-backend + t7b · jaegi-step · spec-test · long-test)
#   2. 모듈: Qwen3-8B BF16(--빠른 --BF16) — main 블록 2, 새 블록 2(생성기 그대로) · 3 · 4(모듈 소스 끝의 실행한도 주석 — 뒤의 것이 이긴다).
#      Qwen2.5-7B Q4_K_M(앱의 기본 빠른 모듈 — --빠른 --KV8 --F2) — 새 블록 2 · 3 · 4
#   3. 고르기(재기_걸음 --distinct-slots): BF16 — 블록 2 넓은(--narrow-merge 0) · 늘 좁은(−1), 블록 3 · 4 늘 좁은 — 깊이 640,2048(행 1 … 64) ·
#      8192(행 1 … 16). Q4_K_M — 같은 넷, 깊이 640,2048(행 1 … 64). → pick.json(병합 k* · 블록 N*)
#   4. 비트: 시험_7B(main 블록 2 · 새 N* 의 --narrow-merge 0 · −1, Q4_K_M 블록 2 · N*(−1)), 시험_긴문맥(−1) · 시험_추측(새 N*),
#      서버의 같은 값(새 설정의 하나씩 · 동시 8 · 32 · 64 · 순서 섞음 · 다시 띄운 뒤 동시 8, 기준 설정의 하나씩)
#   5. 속도(같은 카드, 번갈아): 새 설정 → vLLM 결정 모드 → 기준(블록 2 · --narrow-merge 0) → 새 설정 → vLLM. 한 요청 · 동시(512 + 256) ·
#      동시(1,000 + 200), 재기/H100/요청.py. GPU 클럭 · 전력을 2 초마다
# 받는 것 없음(모델 · 입력 · vLLM 환경은 원격 서버에 있다). ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
set -u
MAINC=efdc4dbd1cfa32e48a16ce088bc02de282a25e0e
NEWB=perf/decode-attn
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
R=$W/dattn1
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
PORT=44794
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
mkmod() {  # mkmod 빌드 모델꼬리표 gguf 방식(bf16|kq) 블록
  local b=$1 tag=$2 F=$3 mode=$4 n=$5
  local B=$R/bin-$b O=$R/mod-$b-b$n
  mkdir -p $O
  [ -f $O/$tag-$mode.name ] && return 0
  [ -s $O/$tag.json ] || $B/server-cuda --model-check $F > $O/$tag.json 2> $R/log/mc-$b-$tag.err || { say "  모델 확인 실패 $b $tag"; return 1; }
  python3 - $B $O $tag $mode $n <<'PY' || return 1
import json, os, subprocess, sys, time
B, O, tag, mode, n = sys.argv[1:6]
d = json.load(open(f"{O}/{tag}.json", encoding="utf-8"))
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
if mode == "bf16":
    if not d.get("bf16_ok"):
        print(f"bf16_ok 가 참이 아니다: {d.get('bf16_ok')}"); sys.exit(1)
    extra, suf = ["--빠른", "--BF16"], "_빠른_BF16"
else:                                    # 앱의 기본 빠른 모듈(k-양자화) — 8비트 KV · 빠른 어텐션(qwen3 구조는 F2B)
    if not (d.get("kv8_ok") and d.get("fast_attention_ok")):
        print(f"kv8_ok · fast_attention_ok 가 참이 아니다: {d.get('kv8_ok')} · {d.get('fast_attention_ok')}"); sys.exit(1)
    fa = "F2B" if d.get("f2b") else "F2"
    extra, suf = ["--빠른", "--KV8", f"--{fa}"], f"_빠른_{fa}_KV8"
gl, ptx = f"{O}/{name}{suf}.gl", f"{O}/{name}{suf}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + extra, capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
if n != "2":                             # 실행한도 주석은 뒤의 것이 이긴다(PTX 뒷단 — 실행한도찾기)
    with open(gl, "a", encoding="utf-8") as f:
        f.write(f"\n(* 실행한도 정수조각어텐션넷표 128 {n} *)\n")
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
open(f"{O}/{tag}-{mode}.name", "w", encoding="utf-8").write(name + suf)
print(f"  모듈 {os.path.basename(O)} {tag} {mode}: {name}{suf} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB")
PY
}
mod() { echo $R/mod-$1-b$4/$(cat $R/mod-$1-b$4/$2-$3.name).ptx; }      # mod 빌드 모델꼬리표 방식 블록
mkmod main q3 $F8 bf16 2 || exit 1
for n in 2 3 4; do mkmod new q3 $F8 bf16 $n && mkmod new q25 $Q25 kq $n || exit 1; done
say "  BF16 블록 2: main $(sha256sum < $(mod main q3 bf16 2) | cut -c1-16) · 새 $(sha256sum < $(mod new q3 bf16 2) | cut -c1-16)"
for n in 2 3 4; do
  say "  블록 $n: BF16 $(sha256sum < $(mod new q3 bf16 $n) | cut -c1-16) · Q4_K_M $(sha256sum < $(mod new q25 kq $n) | cut -c1-16) · minnctapersm $(grep -c "minnctapersm $n" $(mod new q3 bf16 $n))"
done

say "== 3. 고르기 — 재기_걸음 $(date -u +%T)"
stepm() {  # stepm 태그 모듈 gguf 최대길이 깊이들 행들 좁은
  local tag=$1 P=$2 F=$3 L=$4 dep=$5 rows=$6 nm=$7
  local out=$R/step/$tag.txt
  [ -f $R/done/step-$tag ] && return 0
  local t0=$(date +%s)
  $R/bin-new/jaegi-step $F $P $R/in/long.bin $L --깊이 $dep --행 $rows --distinct-slots --번 10 --narrow-merge $nm > $out 2>&1; local rc=$?
  say "  걸음 $tag: rc $rc · $(( $(date +%s) - t0 )) 초 · $(gpu)"; grep -E "^깊이" $out | sed -E 's/ · 띄움 합.*//' | cut -c1-80
  [ $rc -eq 0 ] && touch $R/done/step-$tag
}
RA=1,2,4,8,16,32,64
RB=1,2,4,8,16
for cfg in "2 0 w" "2 -1 n" "3 -1 n" "4 -1 n"; do           # 블록 · --narrow-merge · 꼬리표(w 넓은 · n 늘 좁은)
  set -- $cfg
  stepm q3-b$1-$3-A $(mod new q3 bf16 $1) $F8 2112 640,2048 $RA $2
  stepm q3-b$1-$3-B $(mod new q3 bf16 $1) $F8 8256 8192 $RB $2
  stepm q25-b$1-$3-A $(mod new q25 kq $1) $Q25 2112 640,2048 $RA $2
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
def 합(*표들):
    d = {}
    for t in 표들:
        d.update(t)
    return d
측 = {}
for 모 in ("q3", "q25"):
    for n, 꼬 in ((2, "w"), (2, "n"), (3, "n"), (4, "n")):
        측[(모, n, 꼬)] = 합(읽기(f"{R}/step/{모}-b{n}-{꼬}-A.txt"), 읽기(f"{R}/step/{모}-b{n}-{꼬}-B.txt"))
ATT, 넓, 좁 = "정수조각어텐션넷표", "정수조각접기넓표", "정수조각접기표"
그룹 = lambda d: d // 1024 + 1                 # 재기_걸음 --distinct-slots: 행마다 위치 d(엔진표.gl 의 표걸음 — 가장 먼 위치 / 1024 + 1)
# 병합의 k*: 후보 k 마다 규칙(B ≥ k × G 이면 좁은 판, k 0 은 늘 넓은 판)이 고른 판의 걸음 ÷ 두 판 가운데 빠른 것 − 1(손해) —
# 가장 큰 손해가 가장 작은 k(같으면 손해의 합, 그것도 같으면 작은 k)
점 = []
print("병합 — 늘 좁은 ÷ 넓은(걸음 그래프, 블록 2)")
for 모 in ("q3", "q25"):
    w, n_ = 측[(모, 2, "w")], 측[(모, 2, "n")]
    for d in sorted({k[0] for k in w} & {k[0] for k in n_}):
        행들 = sorted(b for (dd, b) in w if dd == d and (dd, b) in n_)
        print(f"  {모} 깊이 {d}(그룹 {그룹(d)}): " + " · ".join(f"행 {b} {n_[(d, b)]['graph'] / w[(d, b)]['graph']:.3f}" for b in 행들))
        for b in 행들:
            점.append((모, d, b, w[(d, b)]["graph"], n_[(d, b)]["graph"]))
손해표 = {}
for k in (0, 1, 2, 4, 8, 16):
    손 = [((tn if (k > 0 and b >= k * 그룹(d)) else tw) / min(tw, tn) - 1) for 모, d, b, tw, tn in 점]
    손해표[k] = (max(손) if 손 else 0.0, sum(손))
    print(f"  k {k}: 가장 큰 손해 {손해표[k][0] * 100:.2f} % · 손해의 합 {손해표[k][1] * 100:.2f} %")
kstar = min(손해표, key=lambda k: (round(손해표[k][0], 4), round(손해표[k][1], 4), k)) if 점 else 0
# 블록 N*: 블록 3 · 4 의 어텐션 커널 시간이 잰 어디서든(두 모델) 블록 2 의 1.02 배를 넘으면 뺀다 — 남은 것 가운데 q3 깊이 640 행 64 에서
# 가장 짧은 것(병합과 따로인 커널이라 늘 좁은 판의 측정에서)
print("어텐션 커널(정수조각어텐션넷표) — 블록 n ÷ 블록 2")
후보 = {2: True}
for n in (3, 4):
    된 = True
    for 모 in ("q3", "q25"):
        a2, an = 측[(모, 2, "n")], 측[(모, n, "n")]
        비들 = []
        for k in sorted(a2):
            if k in an and ATT in a2[k]["k"] and ATT in an[k]["k"]:
                r = an[k]["k"][ATT] / a2[k]["k"][ATT]
                비들.append((k, r))
                된 = 된 and r <= 1.02
        print(f"  블록 {n} {모}: " + " · ".join(f"{k[0]}/{k[1]} {r:.3f}" for k, r in 비들))
        된 = 된 and len(비들) > 0
    후보[n] = 된
def 어텐션(n, 모="q3", k=(640, 64)):
    t = 측[(모, n, "n")].get(k)
    return t["k"].get(ATT) if t else None
골 = [n for n in (2, 3, 4) if 후보[n] and 어텐션(n) is not None]
Nstar = min(골, key=lambda n: (어텐션(n), n)) if 골 else 2
# D1: q3 깊이 640 행 64 — 새(N* 의 어텐션 + k* 가 고른 병합) ÷ 기준(블록 2 의 어텐션 + 넓은 병합)
기 = 측[("q3", 2, "w")].get((640, 64))
새 = 측[("q3", Nstar, "n")].get((640, 64))
D1 = None
if 기 and 새 and ATT in 기["k"] and 넓 in 기["k"] and ATT in 새["k"] and 좁 in 새["k"]:
    새병합 = 새["k"][좁] if (kstar > 0 and 64 >= kstar * 그룹(640)) else 기["k"][넓]
    D1 = (새["k"][ATT] + 새병합) / (기["k"][ATT] + 기["k"][넓])
    print(f"D1: 기준 어텐션 {기['k'][ATT]:.3f} + 병합 {기['k'][넓]:.3f} ms · 새 {새['k'][ATT]:.3f} + {새병합:.3f} ms → {D1:.3f}")
결과 = {"kstar": kstar, "Nstar": Nstar, "loss": {str(k): v for k, v in 손해표.items()}, "candidates": {str(k): v for k, v in 후보.items()}, "D1": D1}
print("pick", json.dumps(결과, ensure_ascii=False))
json.dump(결과, open(f"{R}/step/pick.json", "w"), ensure_ascii=False)
PY
cat $R/step/pick.txt
[ -s $R/step/pick.json ] || { say "멈춤: 고르기 결과가 없다"; exit 1; }
KS=$(python3 -c "import json; print(json.load(open('$R/step/pick.json'))['kstar'])")
NS=$(python3 -c "import json; print(json.load(open('$R/step/pick.json'))['Nstar'])")
say "  고름: 병합 k* = $KS · 블록 N* = $NS"

say "== 4a. 비트 — 시험_7B 다섯 실행 경로 $(date -u +%T)"
run7() {  # run7 빌드 태그 gguf 모듈 [시험_7B 인자…]
  local b=$1 tag=$2 F=$3 P=$4; shift 4
  local O=$R/bits/t7b-$tag
  [ -f $R/done/t7b-$tag ] && return 0
  rm -rf $O; mkdir -p $O
  local t0=$(date +%s)
  $R/bin-$b/t7b $F $P $R/in/t7b-q3.bin $O "$@" > $O.log 2>&1
  local rc=$?
  rm -f $O/*.bin
  say "  t7b $tag: rc $rc · $(( $(date +%s) - t0 )) 초 · $(tail -n 1 $O.log | cut -c1-80)"
  [ $rc -eq 0 ] && grep -q '모두 같음 1' $O/요약.txt 2> /dev/null && grep -q '오류칸 0' $O/요약.txt && touch $R/done/t7b-$tag
}
bits_ok=1
요약() { sha256sum < $R/bits/t7b-$1/요약.txt 2> /dev/null | cut -c1-64; }
run7 main q3-main $F8 $(mod main q3 bf16 2)
run7 new q3-new-w $F8 $(mod new q3 bf16 $NS) --narrow-merge 0
run7 new q3-new-n $F8 $(mod new q3 bf16 $NS) --narrow-merge -1
a=$(요약 q3-main); b=$(요약 q3-new-w); c=$(요약 q3-new-n)
say "  BF16 요약: main ${a:0:16} · 새(블록 $NS, 넓은) ${b:0:16} · 새(블록 $NS, 좁은) ${c:0:16} · $([ -n "$a" ] && [ "$a" = "$b" ] && [ "$a" = "$c" ] && echo 같음 || echo 다름)"
[ -n "$a" ] && [ "$a" = "$b" ] && [ "$a" = "$c" ] || bits_ok=0
run7 new q25-b2 $Q25 $(mod new q25 kq 2)
run7 new q25-bN $Q25 $(mod new q25 kq $NS) --narrow-merge -1
a=$(요약 q25-b2); b=$(요약 q25-bN)
say "  Q4_K_M 요약: 블록 2 ${a:0:16} · 블록 $NS(좁은) ${b:0:16} · $([ -n "$a" ] && [ "$a" = "$b" ] && echo 같음 || echo 다름)"
[ -n "$a" ] && [ "$a" = "$b" ] || bits_ok=0
for t in q3-main q3-new-w q3-new-n q25-b2 q25-bN; do [ -f $R/done/t7b-$t ] || bits_ok=0; done

say "== 4b. 비트 — 시험_긴문맥 · 시험_추측(새, 블록 $NS) $(date -u +%T)"
P=$(mod new q3 bf16 $NS)
if [ ! -f $R/done/long ]; then
  $R/bin-new/long-test $F8 $P $R/in/long.bin 9216 2048,8192 --narrow-merge -1 > $R/bits/long.log 2>&1; rc=$?
  say "  시험_긴문맥(--narrow-merge -1): rc $rc · $(tail -n 1 $R/bits/long.log | cut -c1-110)"
  [ $rc -eq 0 ] && grep -q "다른 경우 0" $R/bits/long.log && touch $R/done/long || bits_ok=0
fi
if [ ! -f $R/done/spec ]; then
  $R/bin-new/spec-test $F8 $P $R/in/long.bin > $R/bits/spec.log 2>&1; rc=$?
  say "  시험_추측: rc $rc · $(tail -n 1 $R/bits/spec.log | cut -c1-110)"
  [ $rc -eq 0 ] && touch $R/done/spec || bits_ok=0
fi

g_start() {  # g_start 설정(new|base) 슬롯 문맥 기록이름
  local set=$1 slots=$2 ctx=$3 name=$4
  local P=$(mod new q3 bf16 $NS) nm=$KS
  [ $set = base ] && { P=$(mod new q3 bf16 2); nm=0; }
  setsid $R/bin-new/server-cuda $F8 --ptx $P --slots $slots --ctx $ctx --port $PORT --name m --no-spec --narrow-merge $nm > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $R/src-new/재기/H100/기다림.py $URL $PID 1800 || { say "  GeulPU 서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · $set(블록 $( [ $set = base ] && echo 2 || echo $NS ) · 병합 k $nm) · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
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
if [ "$KS" = 0 ] && [ "$NS" = 2 ]; then
  say "  고른 것이 기준과 같다(k* 0 · N* 2) — 속도의 견줌을 하지 않는다"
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
  local D=$R/src-new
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

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu) · 비트 $([ $bits_ok = 1 ] && echo 통과 || echo 못미침) · k* $KS · N* $NS"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && say "vLLM 서버가 남아 있다" || say "남은 vLLM 서버 없음"
