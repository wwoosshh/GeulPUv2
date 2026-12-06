#!/usr/bin/env python3
"""요청 글 안의 U+0000(JSON 의 \\u0000)을 서버가 받는가 — 토큰은 llama.cpp(= Hugging Face 토크나이저)와 같고, 답에서는 \\u0000 으로 쓰는가.
PDF 에서 뽑은 글에는 NUL 이 흔하다(판정 모델 조사의 공통 500편에서 읽기 호출 2,210 개 가운데 19 개 — 0.24.1 은 400 으로 거절했다).
표준 라이브러리와 llama.cpp 의 어휘(시험/품질.py 의 라마어휘 — 기대 토큰)만. Qwen3 의 채팅 틀(생각 끔)을 쓰는 모델(Qwen3-0.6B 등).

  python -I 시험/널요청.py <서버.exe> <모델.gguf> <llama.cpp 폴더> --ptx <모듈.ptx> [--포트 8095]

1. /tokenize 의 prompt — NUL 이 든 글 다섯이 llama.cpp 의 llama_tokenize(같은 바이트 · 특수 토큰 풂)와 같은 토큰인가
2. /tokenize 의 messages — 틀을 손으로 그린 글(Qwen3 · 생각 끔)의 llama.cpp 토큰과 같은가(NUL 없는 대조 글이 먼저 같아야 한다)
3. /tokenize 의 tools — 도구 설명의 NUL 이 틀의 tojson 에서 \\u0000 여섯 글자가 되는가(transformers 의 json.dumps — 대조 글과 함께)
4. /v1/chat/completions — 200 · 답이 있는가
5. /v1/completions 의 echo — 답 글이 원문 그대로인가(NUL 이 응답 JSON 에서 \\u0000 으로)
끝 줄 '널 요청: 모두 통과' 면 종료 0.
"""
import argparse
import ctypes
import http.client
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

PROMPTS = ["A\x00B", "PDF 추출\x00텍스트 \x00\x00 끝", "\x00", "12\x0034 \x00. \x00's", "<|im_start|>user\nA\x00B<|im_end|>\n"]
틀림 = 0


def 판(이름, 맞음, 덧=""):
    global 틀림
    틀림 += 0 if 맞음 else 1
    print(f"{'통과' if 맞음 else '실패'}  {이름}{(' — ' + 덧) if 덧 else ''}", flush=True)


def 요청(포트, 길, 몸):
    c = http.client.HTTPConnection("127.0.0.1", 포트, timeout=600)
    c.request("POST", 길, json.dumps(몸).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    d = r.read()
    c.close()
    return r.status, (json.loads(d) if d[:1] in (b"{", b"[") else d.decode("utf-8", "replace"))


def 틀(메시지들, 도구=None):
    """Qwen3 의 공식 채팅 틀(add_generation_prompt · enable_thinking 거짓) — 사용자 · 시스템 말과 도구만"""
    s = ""
    if 도구:
        s += "<|im_start|>system\n"
        if 메시지들 and 메시지들[0]["role"] == "system":
            s += 메시지들[0]["content"] + "\n\n"
        s += ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures "
              "within <tools></tools> XML tags:\n<tools>")
        for t in 도구:
            s += "\n" + json.dumps(t, ensure_ascii=False)
        s += ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> "
              "XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    elif 메시지들 and 메시지들[0]["role"] == "system":
        s += "<|im_start|>system\n" + 메시지들[0]["content"] + "<|im_end|>\n"
    for m in 메시지들:
        if m["role"] == "user":
            s += "<|im_start|>user\n" + m["content"] + "<|im_end|>\n"
    return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe")
    p.add_argument("gguf")
    p.add_argument("llama")
    p.add_argument("--ptx", required=True)
    p.add_argument("--포트", type=int, default=8095)
    a = p.parse_args()
    import 품질 as QQ                                                  # noqa: E402 — llama.cpp 의 어휘만(vocab_only)
    어휘 = QQ.라마어휘(a.llama, a.gguf)

    def 라마(글):
        b = 글.encode("utf-8")
        buf = (ctypes.c_int32 * (len(b) + 16))()
        n = 어휘.L.llama_tokenize(어휘.vocab, b, len(b), buf, len(b) + 16, True, True)
        assert n >= 0
        return [int(x) for x in buf[:n]]

    서버 = subprocess.Popen([a.exe, a.gguf, "--포트", str(a.포트), "--슬롯", "2", "--문맥", "4096", "--ptx", a.ptx],
                          stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if 서버.poll() is not None:
                raise SystemExit(f"서버가 멈췄다(종료 {서버.returncode})")
            try:
                c = http.client.HTTPConnection("127.0.0.1", a.포트, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > 300:
                raise SystemExit("서버가 300 초 안에 뜨지 않았다")
            time.sleep(0.5)
        print(f"서버 뜸 {time.time() - t0:.1f} 초", flush=True)
        # 1
        for k, 글 in enumerate(PROMPTS):
            s, d = 요청(a.포트, "/tokenize", {"prompt": 글})
            기대 = 라마(글)
            판(f"1 /tokenize prompt {k}", s == 200 and d.get("tokens") == 기대, f"HTTP {s}, 토큰 {len(기대)}" if s == 200 else f"HTTP {s} {str(d)[:120]}")
        # 2
        kw = {"chat_template_kwargs": {"enable_thinking": False}}
        for 이름, 말 in (("대조(NUL 없음)", "Read: xy and z."), ("NUL", "Read: x\x00y and \x00\x00z.")):
            ms = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": 말}]
            s, d = 요청(a.포트, "/tokenize", dict(messages=ms, **kw))
            판(f"2 /tokenize messages {이름}", s == 200 and d.get("tokens") == 라마(틀(ms)), f"HTTP {s}" if s == 200 else f"HTTP {s} {str(d)[:120]}")
        # 3
        for 이름, 설명 in (("대조(NUL 없음)", "Find a word in the text."), ("NUL", "Find a\x00word\x00 in the text.")):
            도구 = [{"type": "function", "function": {"name": "find", "description": 설명,
                                                     "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}]
            ms = [{"role": "user", "content": "Find it."}]
            s, d = 요청(a.포트, "/tokenize", dict(messages=ms, tools=도구, **kw))
            판(f"3 /tokenize tools {이름}", s == 200 and d.get("tokens") == 라마(틀(ms, 도구)), f"HTTP {s}" if s == 200 else f"HTTP {s} {str(d)[:120]}")
        # 4
        s, d = 요청(a.포트, "/v1/chat/completions", dict(model="x", messages=[{"role": "user", "content": "Repeat: a\x00b c\x00d"}],
                                                      max_tokens=16, temperature=0, **kw))
        답 = d["choices"][0]["message"]["content"] if s == 200 else ""
        판("4 /v1/chat/completions", s == 200 and len(답) > 0, f"HTTP {s}, 답 {답[:40]!r}" if s == 200 else f"HTTP {s} {str(d)[:120]}")
        # 5
        for k, 글 in enumerate(PROMPTS[:4]):
            s, d = 요청(a.포트, "/v1/completions", {"model": "x", "prompt": 글, "echo": True, "max_tokens": 1, "temperature": 0})
            t = d["choices"][0]["text"] if s == 200 else ""
            판(f"5 /v1/completions echo {k}", s == 200 and t.startswith(글), f"HTTP {s}, 앞 {t[:len(글) + 2]!r}" if s == 200 else f"HTTP {s} {str(d)[:120]}")
    finally:
        서버.terminate()
        try:
            서버.wait(30)
        except subprocess.TimeoutExpired:
            서버.kill()
    print("널 요청: 모두 통과" if 틀림 == 0 else f"널 요청: 실패 {틀림}")
    sys.exit(0 if 틀림 == 0 else 1)


if __name__ == "__main__":
    main()
