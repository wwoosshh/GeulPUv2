#!/usr/bin/env python3
"""작은젬마의 분할 파일 검사와 단일 파일 출력을 확인한다."""
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from 모델모양 import 머리텐서
from 작은젬마 import GR, 원본열기


def 시험(폴더):
    첫 = 폴더 / "gemma-00001-of-00002.gguf"
    둘 = 폴더 / "gemma-00002-of-00002.gguf"
    출력 = 폴더 / "small.gguf"
    메타 = [("general.architecture", "gemma4"), ("gemma4.block_count", 30)]
    분할 = [("split.count", 2), ("split.tensors.count", 2)]
    행렬 = "blk.29.ffn_down_exps.weight"
    크기 = [704, 1, 2]
    내용 = bytes(range(256)) * 11
    첫.write_bytes(머리텐서(메타 + 분할 + [("split.no", 0)], [("output_norm.weight", [1], GR.F32)]) + bytes(32))

    def 조각(i=1, 이름=행렬):
        둘.write_bytes(머리텐서(분할 + [("split.no", i)], [(이름, 크기, GR.BF16)]) + 내용)

    def 거절(입력=첫, 결과=출력):
        try:
            원본열기(입력, 결과)
        except (ValueError, FileNotFoundError):
            return
        raise AssertionError(입력)

    거절()
    조각(0)
    거절()
    조각(이름="output_norm.weight")
    거절()
    조각()
    거절(둘)
    거절(첫, 둘)
    도구 = Path(__file__).with_name("작은젬마.py")
    subprocess.run([sys.executable, "-I", "-X", "utf8", 도구, 첫, 출력, "--층", "29"], check=True)
    g, 출처 = 원본열기(출력, 폴더 / "again.gguf")
    assert g.meta["gemma4.block_count"] == 1 and not any(k.startswith("split.") for k in g.meta)
    assert set(출처) == {"output_norm.weight", "blk.0.ffn_down_exps.weight"}
    t, dims, raw = g.원("blk.0.ffn_down_exps.weight")
    assert t == GR.BF16 and list(dims) == 크기 and raw.tobytes() == 내용
    print("통과  두 조각의 단일 GGUF 변환과 잘못된 입력 5가지")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as 폴더:
        시험(Path(폴더))
