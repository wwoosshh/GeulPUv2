#!/usr/bin/env python3
"""작은 SentencePiece와 바이트 BPE GGUF로 채팅 틀의 턴 종료 토큰을 확인한다. 외부 어휘나 GPU가 필요 없다."""
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from GGUF쓰기 import 짓기


def 어휘(틀, 표지, 종류, eot):
    낱말 = ["<unk>", "<s>", "</s>", 표지] + [f"<0x{b:02X}>" for b in range(256)]
    키 = [
        ("tokenizer.ggml.model", 8, "llama"),
        ("tokenizer.ggml.tokens", 9, (8, 낱말)),
        ("tokenizer.ggml.token_type", 9, (5, [2, 3, 3, 종류] + [6] * 256)),
        ("tokenizer.ggml.scores", 9, (6, [0.0] * len(낱말))),
        ("tokenizer.ggml.eos_token_id", 4, 2),
    ]
    if 틀 is not None:
        키.append(("tokenizer.chat_template", 8, 틀))
    if eot:
        키.append(("tokenizer.ggml.eot_token_id", 4, 3))
    return 짓기(키, [], 32)


def 시험(exe):
    끝 = "<|end|>"
    틀 = "{{ message.content }}<|end|>"
    경우 = [
        (틀, 끝, 4, False, [2, 3]),
        (틀, 끝, 3, False, [2, 3]),
        (틀, 끝, 4, True, [2, 3]),
        (틀, 끝, 1, False, [2]),
        (None, 끝, 4, False, [2]),
        ("{{ message.content }}</s>", 끝, 4, False, [2]),
        (틀, "<|other|>", 4, False, [2]),
        (None, 끝, 4, True, [2, 3]),
    ]
    with tempfile.TemporaryDirectory() as 폴더:
        파일 = Path(폴더) / "vocab.gguf"
        for 원문, 표지, 종류, eot, 기대 in 경우:
            파일.write_bytes(어휘(원문, 표지, 종류, eot))
            결과 = subprocess.check_output([exe, "--끝목록", 파일], timeout=15)
            실제 = list(map(int, 결과.split()))
            if 실제 != 기대:
                raise AssertionError((원문, 표지, 종류, eot, 기대, 실제))
    print(f"SentencePiece 끝 토큰 {len(경우)}건 통과")


def 파이미니시험(exe):
    # 작은 바이트 BPE. 제어 표지 번호는 원본과 달리 256부터다.
    바이트 = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    남음 = [i for i in range(256) if i not in 바이트]
    표지 = ["<|endoftext|>", "<|end|>", "<|user|>", "<|tool_call|>", "<|assistant|>", "<|endofprompt|>"]
    낱말 = [chr(i if i in 바이트 else 256 + 남음.index(i)) for i in range(256)] + 표지
    틀 = "{{ message.content }}<|end|>"
    키 = [("tokenizer.ggml.model", 8, "gpt2"), ("tokenizer.ggml.pre", 8, "gpt-4o"),
         ("tokenizer.ggml.tokens", 9, (8, 낱말)), ("tokenizer.ggml.merges", 9, (8, [])),
         ("tokenizer.ggml.token_type", 9, (5, [1] * 256 + [3] * len(표지))),
         ("tokenizer.ggml.eos_token_id", 4, 256)]
    글들 = ["<|user|> \t\nA", "<|end|>\u3000<|assistant|>\n", "<|tool_call|> \u2003B",
          "<|endoftext|> C", "<|endofprompt|> D", "E <|end|>\u00a0 F"]
    기대 = [[258, 65], [257, 260], [259, 66], [256, 32, 67], [261, 32, 68], [69, 32, 257, 70]]
    with tempfile.TemporaryDirectory() as 폴더:
        파일, 입력, 출력 = [Path(폴더) / 이름 for 이름 in ("vocab.gguf", "in", "out")]
        입력.write_bytes("".join(x + "\n__ggml_vocab_test__\n" for x in 글들).encode())
        for 구조, 원문, 끝 in (("phi3", 틀, [256, 257]), ("phi3", "other", [256]), ("llama", 틀, [256])):
            파일.write_bytes(짓기(키 + [("general.architecture", 8, 구조), ("tokenizer.chat_template", 8, 원문)], [], 32))
            실제 = list(map(int, subprocess.check_output([exe, "--끝목록", 파일], timeout=15).split()))
            if 실제 != 끝:
                raise AssertionError((구조, 원문, 끝, 실제))
            for 제어 in (True, False):
                subprocess.run([exe, 파일, 입력, 출력] + (["--특수"] if 제어 else []), check=True, timeout=15)
                행 = [list(map(int, x.split())) for x in 출력.read_bytes().splitlines()]
                if not 제어:
                    if 행 != [list(x.encode()) for x in 글들]:
                        raise AssertionError(("제어 표지를 풀지 않는 글", 구조, 행))
                elif 구조 == "phi3":
                    if 행 != 기대:
                        raise AssertionError((기대, 행))
                elif 행[0] != [258, 32, 9, 10, 65]:
                    raise AssertionError(("다른 구조의 공백", 행))
    print("Phi-4 Mini 제어 표지 · 종료와 다른 구조의 공백 보존 통과")


if __name__ == "__main__":
    시험(sys.argv[1])
    파이미니시험(sys.argv[1])
