#!/usr/bin/env python3
"""GeulPU 와 vLLM — 모델 · 형식을 넓힌 비교(문서/vLLM비교.md)의 질: 같은 글의 다음 토큰 음의 로그확률(NLL) 평균.

  vllm-venv/bin/python nll.py ids  <HF 폴더(토크나이저)> <wiki.test.raw> <출력 ids.json> [--bos]
                                    글 넷(오프셋 0 · 400,000 · 800,000 · 1,100,000 글자) × 2,048 토큰 — 그 모델의 토크나이저로. --bos 면 맨 앞에
                                    BOS 토큰 하나 + 글 2,047 토큰(Gemma 는 BOS 없이는 분포 밖이다 — 12-11 첫 실행은 BOS 없이 NLL 6 ~ 7)
  python3 nll.py send <url> <ids.json> <출력.json> [--tag 이름]                                엔진에 echo + logprobs 로 보내 NLL 을 셈한다

send 는 OpenAI 호환 /v1/completions 에 토큰 번호 프롬프트 · max_tokens 1 · echo · logprobs 1 을 보낸다 — GeulPU(echo 점수)와 vLLM 모두
choices[0].logprobs.token_logprobs 의 앞이 프롬프트 토큰(첫 토큰은 null)이다. NLL = −(프롬프트의 둘째 토큰부터의 로그확률 평균). 표준
라이브러리만(ids 만 transformers).
"""
import json
import sys
import time
import urllib.request

OFFSETS = (0, 400000, 800000, 1100000)
N = 2048


def ids(hf, wiki, out, bos=False):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf)
    head = []
    if bos:
        if tok.bos_token_id is None:
            sys.exit(f"{hf}: 토크나이저에 BOS 가 없다")
        head = [tok.bos_token_id]
    text = open(wiki, encoding="utf-8").read()
    items = []
    for off in OFFSETS:
        piece = text[off: off + 40000]
        t = tok(piece, add_special_tokens=False)["input_ids"][:N - len(head)]
        if len(t) < N - len(head):
            sys.exit(f"오프셋 {off}: 토큰 {len(t)} < {N - len(head)}")
        items.append({"offset": off, "ids": head + t})
    json.dump({"hf": hf, "n": N, "bos": head, "items": items}, open(out, "w", encoding="utf-8"))
    print(f"ids: {hf} · 글 {len(items)} × {N} 토큰{f' (맨 앞 BOS {head[0]} {tok.bos_token!r})' if head else ''} → {out}")


def send(url, src, out, tag):
    d = json.load(open(src, encoding="utf-8"))
    res = []
    for it in d["items"]:
        body = {"model": "m", "prompt": it["ids"], "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 1, "stream": False}
        r = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(r, timeout=3600) as f:
            j = json.loads(f.read().decode("utf-8"))
        lp = j["choices"][0]["logprobs"]["token_logprobs"]
        n = len(it["ids"])
        vals = [float(x) for x in lp[1:n] if x is not None]
        if len(vals) != n - 1:
            raise SystemExit(f"오프셋 {it['offset']}: 프롬프트 로그확률 {len(vals)} 개(바란 것 {n - 1})")
        nll = -sum(vals) / len(vals)
        res.append({"offset": it["offset"], "nll": nll, "s": round(time.perf_counter() - t0, 2)})
        print(f"{tag} 오프셋 {it['offset']}: NLL {nll:.5f}", flush=True)
    mean = sum(x["nll"] for x in res) / len(res)
    json.dump({"tag": tag, "mean_nll": mean, "items": res}, open(out, "w", encoding="utf-8"))
    print(f"{tag}: NLL 평균 {mean:.5f}", flush=True)


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "ids":
        ids(sys.argv[2], sys.argv[3], sys.argv[4], "--bos" in sys.argv[5:])
    elif len(sys.argv) >= 5 and sys.argv[1] == "send":
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "nll"
        send(sys.argv[2], sys.argv[3], sys.argv[4], tag)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
