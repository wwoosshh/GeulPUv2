"""GPT-OSS의 새 판을 자료 생성(CPU)과 비트 대조(CUDA)로 나누어 시험한다.

python -I -X utf8 시험/gptoss판.py 자료 test.zip
python -I -X utf8 시험/gptoss판.py 대조 test.zip model.ptx
"""
import argparse
import ctypes
from pathlib import Path
import struct
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
행 = 17
묶행 = 5
깊이 = 2880
질의폭 = 4096
위치 = 1148


def 자료(경로):
    import numpy as np
    import 참조gptoss as R
    C, F = R.C, np.float32
    rng = np.random.default_rng(20270102)
    표 = {}

    def 난수(*shape):
        return rng.standard_normal(shape).astype(F)

    # 32개 전문가가 모두 동점인 행과, 이미 고른 음수 점수가 후보에 다시 끼면 안 되는 행.
    a, b = 난수(행, 32), 난수(32)
    a[0] = -b
    a[1] -= 20
    a[2, 0] = F(150)
    idx, w = R.고르기(C.더(a, b))
    표.update(scores=a, bias=b, ids=idx.astype('<i8'), prob=w)

    # GGUF의 E2M1 니블을 32칸 블록의 글 엔진 배치로 바꾼다. 서로 다른 전문가의 치우침을 준다.
    K, N = 64, 192
    x = 난수(묶행, K)
    bias = 난수(2, N)
    raw = rng.integers(0, 256, (2, N, K // 32, 17), np.uint8)
    raw[..., 0] = rng.integers(118, 129, raw[..., 0].shape, np.uint8)
    packed = []
    expected = np.zeros((묶행, N), F)
    offsets = []
    for e, ids in enumerate(([0, 1], [4])):
        q, d = C.풀기MXFP4(raw[e], N, K)
        expected[ids] = C.행렬곱블라스(x[ids], q, d, bias[e])
        codes = raw[e, :, :, 1:].transpose(1, 0, 2)
        nibbles = np.concatenate((codes & 15, codes >> 4), axis=2)
        slots = [base + k + half for base in (0, 16, 4, 20) for half in (0, 8) for k in range(4)]
        codes = nibbles[..., slots]
        values = (codes[..., ::2] | (codes[..., 1::2] << 4)).tobytes()
        scales = raw[e, :, :, 0].T.tobytes()
        off = sum(map(len, packed))
        offsets.extend((off // 4, (off + len(values)) // 4))
        packed.extend((values, scales))
    표.update(input=x, mx=np.frombuffer(b"".join(packed), np.uint8), ebias=bias,
              eoffset=np.asarray(offsets, '<i8'), split=np.array([0, 4, 8, 2, 5], '<i8'), product=expected)

    gate, up = 난수(묶행, 깊이) * 10, 난수(묶행, 깊이) * 10
    gate[0, :5] = [-9, -7, 0, 7, 9]
    up[0, :5] = [-8, -7, -1, 7, 8]
    표["gu"] = np.stack((gate.reshape(묶행, -1, 32), up.reshape(묶행, -1, 32)), axis=2)
    표["activation"] = R.문(gate, up)

    # 1024위치의 묶음 경계가 128토큰 창에서 사라지는 지점 전후를 함께 본다.
    sink = 난수(64)
    blocks = 난수(묶행, 64, 2, 132)
    blocks[:, :, :, 1] = np.abs(blocks[:, :, :, 1]) + 1
    표.update(sink=sink, blocks=blocks)
    for window in [0, 128]:
        expected = np.empty((묶행, 64, 64), F)
        for i in range(묶행):
            state = sink, np.ones(64, F), np.zeros((64, 64), F)
            first = (위치 + i - window + 1) // 1024 if window else 0
            for j in range(first, 2):
                block = blocks[i, :, j]
                state = C._접기(*state, block[:, 0], block[:, 1], block[:, 4:68])
            expected[i] = C.나눔(state[2], state[1][:, None])
        표["out" + str(window)] = expected
    with zipfile.ZipFile(경로, 'x') as z:
        for key, arr in 표.items():
            z.writestr(key, arr.tobytes())


def 대조(경로, ptx):
    from 쿠다드라이버 import 드라이버
    d = 드라이버()
    with zipfile.ZipFile(경로) as z:
        table = {name: z.read(name) for name in z.namelist()}

    def up(key):
        data = table[key]
        p = d.할당(len(data))
        d.확인(d.cu.cuMemcpyHtoD_v2(p, data, len(data)))
        return p

    def down(p, n):
        a = ctypes.create_string_buffer(n)
        d.확인(d.cu.cuMemcpyDtoH_v2(a, p, n))
        return a.raw

    def check(name, p, expected):
        got = down(p, len(expected))
        if got != expected:
            i = next(k for k, (x, y) in enumerate(zip(got, expected)) if x != y) // 4
            raise AssertionError(f"{name} at {i}, {got[4*i:4*i+4].hex()} != {expected[4*i:4*i+4].hex()}")
        print(name, len(expected), "bytes OK", flush=True)

    def run(name, grid, threads, *args):
        vals = [ctypes.c_int64(v) for v in args]
        ps = (ctypes.c_void_p * len(vals))(*(ctypes.addressof(v) for v in vals))
        d.확인(d.cu.cuLaunchKernel(d.함수(mod, name), grid[0], grid[1], 1, threads, 1, 1, 0, None, ps, None))
        d.맞추기()

    def 공간(width):
        return (2 * 묶행 * width, 4 * (width // 32) * 64)

    def 변환(key, width):
        z, i = [d.할당(n) for n in 공간(width)]
        run("정수로", ((width + 1023) // 1024, 묶행), 256, up(key), z, i, 묶행, width)
        return z, i

    def 자리대조(name, width, a, b):
        for key, n, p, q in zip(("digits", "info"), 공간(width), a, b):
            check(name + "/" + key, p, down(q, n))

    try:
        mod = d.모듈(ptx.read_bytes())
        ids, w = d.할당(행 * 4 * 8), d.할당(행 * 4 * 4)
        count, order = d.할당(32 * 8), d.할당(행 * 4 * 8)
        run("MoE라우팅", ((행 + 3) // 4, 1), 128, up("scores"), up("bias"), ids, w, count, order, 행)
        check("ids", ids, table["ids"])
        check("prob", w, table["prob"])
        selected = struct.unpack("<68q", table["ids"])
        places = struct.unpack("<68q", down(order, 행 * 4 * 8))
        counts = struct.unpack("<32q", down(count, 32 * 8))
        for expert, n in enumerate(counts):
            assigned = sorted(p for e, p in zip(selected, places) if e == expert)
            if assigned != list(range(n)):
                raise AssertionError((expert, n, assigned))
        z, i = 변환("input", 64)
        mx = up("mx")
        product = d.할당(len(table["product"]))
        run("정수줄하나_그룹_MXFP4", (2, 묶행), 128, z, i, mx, mx, up("ebias"), product,
            묶행, 64, 192, 192, 0, 0, 192, up("split"), up("eoffset"), 2)
        check("MXFP4", product, table["product"])
        a = [d.할당(n) for n in 공간(깊이)]
        run("GPT문자리로", ((깊이 + 1023) // 1024, 묶행), 256, up("gu"), *a, 묶행, 깊이)
        자리대조("gate", 깊이, a, 변환("activation", 깊이))
        for window in [0, 128]:
            a = [d.할당(n) for n in 공간(질의폭)]
            run("GPT접기", (64, 묶행), 128, up("blocks"), up("sink"), a[1], a[0], 묶행, 위치, 2048, window)
            자리대조(f"sink/{window}", 질의폭, a, 변환("out" + str(window), 질의폭))
    finally:
        d.놓기()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("작업", choices=("자료", "대조"))
    p.add_argument("파일", type=Path)
    p.add_argument("모듈", nargs="?", type=Path)
    args = p.parse_args()
    if args.작업 == "자료":
        자료(args.파일)
    elif args.모듈:
        대조(args.파일, args.모듈)
    else:
        p.error("대조할 PTX 모듈이 필요하다")
