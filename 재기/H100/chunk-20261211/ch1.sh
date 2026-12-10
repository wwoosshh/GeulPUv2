#!/bin/bash
# 청크(서버의 --덩이) 512 → 1,024 (판단 기준: GeulPUv2 문서/대용량처리.md '청크(서버의 --덩이)' — 재기 전에 올림): 원격 서버의 H100(NVL MIG
# 3g.47gb, 계정 a.gordillo)에서 Qwen3-8B BF16 빠른 모드 — 앱이 H100 에서 쓰는 모듈(…_sm90a_빠른_F16A_BF16, 이 가지의 빌드).
#   0. 살피기: GPU 를 쓰는 다른 프로세스 · 우리 서버 · vLLM 서버 · 모델 · 1단계(hv1)의 eq.py
#   1. 빌드(CPU): 가지 → bin(server-cuda · kernel-gen · ptx-backend — build-linux.sh). 글 컴파일러는 고정 판(PIN)
#   2. 모듈: --빠른 --BF16 --F16어텐션 --wgmma(앱의 이름 꼴 …_sm90a_빠른_F16A_BF16)
#   3. 비트(C0): 긴 프롬프트 16 개(1,100 ~ 8,100 토큰, 무작위 토큰 — 시드 고정) × 그리디 256 토큰을 --chunk 512 서버와 --chunk 1024
#      서버에(eq.py — 토큰 · 상위 20 로그확률 · 스텝마다 로짓 해시, 슬롯 4 · 문맥 9,216 · 동시 4). 하나라도 다르면 멈춘다
#   4. 속도(C1): A3-4 의 틀(한 요청 — 슬롯 1 · 문맥 16,384, 동시(512 + 256) · (1,000 + 200) — 슬롯 64 · 문맥 1,280, 재기/H100/요청.py)을
#      청크 512 → 1,024 → 512 → 1,024. GPU 클럭 · 전력을 2 초마다. 끝에 속도표와 판단 기준
# 받는 것 없음(모델 · 입력은 원격 서버에 있다). ~/geulpu-woo 안에서만 일한다. 끝난 단계는 done/ 에 적고 다시 돌리면 건너뛴다.
# bash 의 변수 이름은 ASCII 만(한글 이름은 이 서버의 bash 가 명령으로 읽는다).
set -u
BR=perf/linear-diag
PIN=66810c5b41e5d9176cc999f754d2e486cb6cce67
W=~/geulpu-woo
R=$W/chunk-ch1
H1=$W/hv1
G=$W/geul-pin
F8=$W/models/Qwen3-8B-BF16.gguf
K=$W/cache
C=$W/cuda13
T=$C/targets/x86_64-linux/lib
PORT=44795
URL=http://127.0.0.1:$PORT
mkdir -p $R/log $R/done $R/eq $R/speed $R/mod
cd $W || exit 1
export GIT_CONFIG_GLOBAL=/tmp/woo-gitconfig
git config --global --add safe.directory '*'
export CUDA_CACHE_PATH=$K/nv CUDA_CACHE_MAXSIZE=4294967296
anon() { grep '^anon ' /sys/fs/cgroup/memory.stat | awk '{print int($2/1048576)}'; }
gpu() { nvidia-smi --query-gpu=name,clocks.sm,power.draw,temperature.gpu --format=csv,noheader 2>&1 | head -1; }
say() { echo "[$(date -u +%T)] $*"; }

say "== 0. 살피기 · anon $(anon) MiB · $(gpu) · 남은 디스크 $(df -h ~ | tail -1 | awk '{print $4}')"
nvidia-smi 2> /dev/null | grep -q "No running processes found" || { say "멈춤: GPU 를 쓰는 다른 프로세스가 있다"; nvidia-smi 2>&1 | tail -8; exit 2; }
pgrep -f 'vllm-venv/bin/[v]llm serve' > /dev/null && { say "멈춤: vLLM 서버가 돌고 있다"; exit 2; }
pgrep -f '[s]erver-cuda' > /dev/null && { say "멈춤: GeulPU 서버가 돌고 있다"; exit 2; }
for f in $F8 $H1/eq.py $H1/prompts.json; do [ -e $f ] || { say "멈춤: $f 가 없다"; exit 2; }; done
[ "$(git -C $G rev-parse HEAD 2> /dev/null)" = "$PIN" ] || { say "멈춤: $G 가 고정 판 $PIN 이 아니다"; exit 2; }
cp $H1/eq.py $R/ || exit 2
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader,nounits 2>&1 | head -1)"; sleep 2; done ) >> $R/gpu.log 2>&1 &
GPID=$!
PID=""
D=$R/src
B=$R/bin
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
git -C $W/GeulPUv2 fetch -q origin $BR || { say "멈춤: 가지 fetch"; exit 1; }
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

say "== 2. 모듈 $(date -u +%T)"
if ! [ -f $R/mod/name ]; then
  $B/server-cuda --model-check $F8 > $R/mod/q3.json 2> $R/log/mc.err || { say "멈춤: 모델 확인"; head -3 $R/log/mc.err; exit 1; }
  python3 - $B $R/mod <<'PY' || exit 1
import json, os, subprocess, sys, time
B, O = sys.argv[1:3]
d = json.load(open(f"{O}/q3.json", encoding="utf-8"))
if not d.get("bf16_ok") or not d.get("f16a_ok"):
    print(f"bf16_ok · f16a_ok 가 참이 아니다: {d.get('bf16_ok')} · {d.get('f16a_ok')}"); sys.exit(1)
gen, opts, name = d["gen"], d.get("gen_opts") or [], d["module"]
stem = name + "_sm90a_빠른_F16A_BF16"                         # 앱(앱/일.gl)과 같은 이름 꼴 — 엔진이 읽는 끝은 _F16A_BF16
gl, ptx = f"{O}/{stem}.gl", f"{O}/{stem}.ptx"
t = time.time()
a = subprocess.run([f"{B}/kernel-gen"] + gen + [gl] + opts + ["--빠른", "--BF16", "--F16어텐션", "--wgmma"], capture_output=True, text=True)
if a.returncode or not os.path.exists(gl):
    print("kernel-gen failed", (a.stdout + a.stderr)[-400:]); sys.exit(1)
b = subprocess.run([f"{B}/ptx-backend", gl, "-o", ptx], capture_output=True, text=True)
if b.returncode or not os.path.exists(ptx):
    print("ptx-backend failed", (b.stdout + b.stderr)[-400:]); sys.exit(1)
os.remove(gl)
open(f"{O}/name", "w", encoding="utf-8").write(stem)
print(f"  모듈 {stem} · {time.time() - t:.0f} 초 · {os.path.getsize(ptx) / 1e6:.1f} MB · {d['arch']}")
PY
fi
MODP=$R/mod/$(cat $R/mod/name).ptx
say "  모듈 $(basename $MODP) · sha256 $(sha256sum < $MODP | cut -c1-16) · wgmma $(grep -c 'wgmma.mma_async' $MODP) 줄"

g_start() {  # g_start 청크 슬롯 문맥 기록이름
  local chunk=$1 slots=$2 ctx=$3 name=$4
  setsid $B/server-cuda $F8 --ptx $MODP --slots $slots --ctx $ctx --chunk $chunk --port $PORT --name m --no-spec > $R/log/$name.server.log 2>&1 &
  PID=$!
  local t0=$(date +%s)
  python3 $D/재기/H100/기다림.py $URL $PID 1800 || { say "  서버가 뜨지 않음($name)"; tail -n 6 $R/log/$name.server.log | cut -c1-300; stop_server; return 3; }
  say "  서버 준비 $(( $(date +%s) - t0 )) 초 · $name · 청크 $chunk · 슬롯 $slots · 문맥 $ctx · anon $(anon) MiB · $(gpu)"
}

say "== 3. 비트(C0) — 긴 프롬프트 16 개, 청크 512 · 1,024 $(date -u +%T)"
if ! [ -f $R/done/eq ]; then
  python3 - $R/prompts-long.json <<'PY' || exit 1
import hashlib, json, random, sys
r = random.Random(1611)
lens = [1100, 1537, 2049, 2600, 3071, 3500, 4097, 4700, 5121, 5800, 6143, 6600, 7169, 7700, 8000, 8100]
items = []
for i, n in enumerate(lens):
    ids = [r.randrange(1000, 150000) for _ in range(n)]
    items.append({"name": f"long-{i:02d}-{n}", "group": "long", "ids": ids, "sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]})
allids = [x for it in items for x in it["ids"]]
meta = {"model": "Qwen/Qwen3-8B", "n": len(items), "ids_sha256": hashlib.sha256(json.dumps(allids).encode()).hexdigest(), "vocab": 151669,
        "seed": 1611, "lens": lens}
json.dump({"meta": meta, "items": items}, open(sys.argv[1], "w", encoding="utf-8"))
print(f"  긴 프롬프트 {len(items)} 개 · 토큰 {len(allids):,} · ids sha256 {meta['ids_sha256'][:16]}")
PY
  for CH in 512 1024; do
    g_start $CH 4 9216 eq-c$CH || exit 3
    python3 $R/eq.py send --url $URL --kind geulpu --prompts $R/prompts-long.json --out $R/eq/c$CH.json --conc 4 >> $R/log/eq.log 2>&1 || say "  청크 $CH 보내기 실패"
    tail -n 1 $R/log/eq.log | cut -c1-200
    stop_server
  done
  python3 $R/eq.py compare $R/eq/c512.json $R/eq/c1024.json --require-all > $R/eq/compare.txt 2>&1
  EQRC=$?
  cat $R/eq/compare.txt | cut -c1-200
  [ $EQRC = 0 ] || { say "멈춤: 청크 1,024 의 출력이 청크 512 와 다르다(rc $EQRC) — 계약과 다른 결과"; exit 4; }
  touch $R/done/eq
fi

say "== 4. 속도(C1) $(date -u +%T)"
bench() {  # bench 태그 방식(single|conc|conv)
  local tag=$1 what=$2
  local t0=$(date +%s)
  case $what in
    single) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_single --mode single --prefill 512,2048,8192 --depths 64,8192 --out $R/speed/results.jsonl --kind geulpu > $R/log/$tag-single.bench.log 2>&1 ;;
    conc) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conc --mode conc --conc 1,4,8,16,32,64 --out $R/speed/results.jsonl --kind geulpu > $R/log/$tag-conc.bench.log 2>&1 ;;
    conv) python3 $D/재기/H100/요청.py --url $URL --tag ${tag}_conv --mode conc --conc 16,32,64 --conc-prompt 1000 --new 200 --out $R/speed/results.jsonl --kind geulpu > $R/log/$tag-conv.bench.log 2>&1 ;;
  esac || say "  측정 실패 $tag $what"
  printf '%s\t%s\t%s\n' "$tag.$what" "$t0" "$(date +%s)" >> $R/speed/blocks.tsv
  say "   $tag $what 끝 · $(( $(date +%s) - t0 )) 초 · $(gpu)"
}
g_block() {  # g_block 청크 태그
  local chunk=$1 tag=$2
  [ -f $R/done/$tag ] && { say "  $tag 건너뜀"; return 0; }
  say "######## 청크 $chunk ($tag) $(date -u +%T)"
  g_start $chunk 1 16384 $tag-single || return 3
  bench $tag single
  stop_server
  g_start $chunk 64 1280 $tag-conc || return 3
  bench $tag conc
  bench $tag conv
  stop_server
  touch $R/done/$tag
}
g_block 512 c512 || exit 3
g_block 1024 c1024 || exit 3
g_block 512 c512b || exit 3
g_block 1024 c1024b || exit 3

say "== 5. 요약 $(date -u +%T)"
python3 - $R <<'PY'
import json, os, sys
R = sys.argv[1]
p = f"{R}/speed/results.jsonl"
if not os.path.exists(p):
    print("속도 기록 없음"); sys.exit(0)
rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def item(r):
    if r["work"] == "prefill":
        return f"한 요청 프롬프트 {r['tokens']}"
    if r["work"] == "decode":
        return f"한 요청 생성 깊이 {r['depth']}"
    return f"동시 ({r['prompt']} + {r['new']}) {r['concurrency']}"
val = {}
for r in rs:
    val.setdefault(item(r), {})[r["tag"].rsplit("_", 1)[0]] = r["tok_per_s"]
print(f"{'항목':32s} {'512 첫':>9s} {'1024 첫':>9s} {'512 둘':>9s} {'1024 둘':>9s} {'비 첫':>7s} {'비 둘':>7s}")
ratio = {}
for k in sorted(val):
    v = val[k]
    a1, b1, a2, b2 = v.get("c512"), v.get("c1024"), v.get("c512b"), v.get("c1024b")
    r1 = b1 / a1 if a1 and b1 else None
    r2 = b2 / a2 if a2 and b2 else None
    f = lambda x: f"{x:9.1f}" if x else f"{'-':>9s}"
    g = lambda x: f"{x:7.3f}" if x else f"{'-':>7s}"
    print(f"{k:32s} {f(a1)} {f(b1)} {f(a2)} {f(b2)} {g(r1)} {g(r2)}")
    ratio[k] = (r1, r2)
def judge(name, keys, bar):
    ok = all(ratio.get(k) and ratio[k][0] is not None and ratio[k][1] is not None and min(ratio[k]) >= bar for k in keys)
    print(f"{name}(1,024 ÷ 512 ≥ {bar}, 두 번 모두): {' · '.join(f'{ratio[k][0]:.3f}/{ratio[k][1]:.3f}' if ratio.get(k) and None not in ratio[k] else '-' for k in keys)} → {'통과' if ok else '못 미침'}")
    return ok
s1 = judge("프롬프트 8,192 · 2,048", ["한 요청 프롬프트 8192", "한 요청 프롬프트 2048"], 1.05)
rest = sorted(k for k in ratio if k not in ("한 요청 프롬프트 8192", "한 요청 프롬프트 2048"))
s2 = judge("그 밖", rest, 0.97)
print(f"속도 모두: {'통과' if s1 and s2 else '못 미침'}")
PY

say "== 모두 끝 $(date -u '+%F %T') UTC · anon $(anon) MiB · $(gpu)"
pgrep -f '[s]erver-cuda' > /dev/null && say "GeulPU 서버가 남아 있다" || say "남은 GeulPU 서버 없음"
