"""Bits of exact_tile.cc on a PC, without an NPU: the same source, with the NPU's operations written out in aie_on_pc.h.

    python -X utf8 check_tile.py --model Qwen3-0.6B-Q8_0.gguf          about a minute on a desktop
    python -X utf8 check_tile.py --part cpu --model ...                only the CPU time the NPU has to beat

Needs a Clang (zig or clang++ on PATH, or ZIG=<path of zig>) and the libraries of the earlier steps in 빌드/npu/next-stage.

Parts   adder     the adder in aie_on_pc.h against the 256 outputs recorded on the laptop's NPU
        lanes     exact_lane.h against the CPU's fused multiply-add
        extremes  made-up inputs: extreme integers, exponents far apart, cancelling blocks, powers of two, ...
        model     a 64-token request in which every linear layer is computed by the tile program; the logits are compared with the
                  hash recorded in next_stage/results/system-cpu-64.json
        cpu       cpu_layer.c on the FFN layers with 1 to 16 threads
Results go to results/tile-on-pc-<cpu name>.json with the hashes of the sources.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent/'next_stage'
sys.path[:0] = [str(NEXT), str(HERE.parent)]
from native_post import ROOT, C
from cpu_layer import CpuLayer
sys.path.insert(0, str(ROOT/'시험'))
import 참조7B as R

f32, ROWS, COLS = np.float32, 64, 24
SOURCES = ('exact_tile.cc', 'exact_lane.h', 'aie_on_pc.h', 'tile_on_pc.cc', 'check_tile.py')
STATS = ('steps', 'different', 'lanes_redone', 'groups_redone', 'blocks_redone', 'blocks')


def library():
    out = ROOT/'빌드/npu/exact-tile/tile_on_pc.dll'
    out.parent.mkdir(parents=True, exist_ok=True)
    zig, clang = os.environ.get('ZIG') or shutil.which('zig'), shutil.which('clang++')
    if not zig and not clang:
        raise SystemExit('no Clang found: put zig or clang++ on PATH, or set ZIG')
    command = [zig, 'c++', '-target', 'x86_64-windows-gnu', '-mcpu=x86_64_v3'] if zig else [clang, '-march=x86-64-v3']
    if not out.exists() or out.stat().st_mtime < max((HERE/n).stat().st_mtime for n in SOURCES[:4]):
        subprocess.run([*command, '-std=c++20', '-O3', '-ffp-contract=off', '-fwrapv', '-fno-sanitize=undefined', '-shared',
                        '-o', str(out), str(HERE/'tile_on_pc.cc')], check=True)
    lib, p, i = ctypes.CDLL(str(out)), ctypes.c_void_p, ctypes.c_int
    lib.run_tile.argtypes, lib.run_tile.restype = [p]*6 + [i]*6 + [p], None
    lib.add_many.argtypes, lib.add_many.restype = [p]*3 + [i]*2, None
    lib.lane_cases.argtypes, lib.lane_cases.restype = [ctypes.c_uint64, ctypes.c_int64], ctypes.c_int64
    return lib


def adder(report, args, lib, pool):
    """Replays AMD's fp32 multiply-add (mac_elem_*_accuracy_safe: three bfloat16 pieces per factor, nine products) with one adder or the other."""
    saved = np.load(NEXT/'results/device-vector-probe.npz', allow_pickle=False)
    x, y, start = (v.astype(f32) for v in saved['input'])

    def pieces(v):
        out = []
        for _ in range(3):
            u = v.view(np.uint32).astype(np.uint64)
            low, high = u & 0xffff, u >> np.uint64(16)
            up = (low > 0x8000) | ((low == 0x8000) & ((high & np.uint64(1)) == 1))
            piece = ((high + up) << np.uint64(16)).astype(np.uint32).view(f32)
            out.append(piece)
            v = v - piece
        return out
    (a, b, c), (d, e, f) = pieces(x), pieces(y)
    report['adder'] = {}
    for name, ieee in (('npu', 0), ('ieee', 1)):
        def add(p, q):
            p, q = np.ascontiguousarray(p, f32), np.ascontiguousarray(q, f32)
            r = np.empty(p.size, f32)
            lib.add_many(p.ctypes.data, q.ctypes.data, r.ctypes.data, p.size, ieee)
            return r
        total = c*f
        for product in (c*e, b*f, a*f, b*e, d*c, b*d, a*e, a*d):
            total = add(total, product)
        report['adder'][name] = int(np.count_nonzero(add(start, total).view(np.uint32) == saved['actual'].view(np.uint32)))
    print('recorded NPU outputs reproduced: with the NPU adder {npu} of 256, with an IEEE adder {ieee}'.format(**report['adder']), flush=True)
    assert report['adder']['npu'] == 256


def lanes(report, args, lib, pool):
    count = 30_000_000
    different = sum(pool.map(lambda seed: lib.lane_cases(seed, count), range(8)))
    report['lanes'] = dict(cases=8*count, different=different)
    print(f'exact_lane.h: {8*count:,} cases, different {different}', flush=True)
    assert not different


def run(lib, act, q, md, ed, E, tile, ieee, out):
    stats = np.zeros(6, np.int64)
    lib.run_tile(act.ctypes.data, q.ctypes.data, md.ctypes.data, ed.ctypes.data, E.ctypes.data, out.ctypes.data,
                 len(act), len(q), md.shape[1], *tile, ieee, stats.ctypes.data)
    return stats


def extremes(report, args, lib, pool):
    kinds = ('integers', 'exponents', 'cancelling', 'powers', 'near powers', 'small', 'empty blocks')

    def one(kind):
        total, start, seed = np.zeros((2, 6), np.int64), time.perf_counter(), 0
        while time.perf_counter() - start < args.seconds:
            seed += 1
            r, kb = np.random.default_rng([seed, kinds.index(kind)]), 96
            a, q = r.integers(-16384, 16385, (ROWS, kb, 32)), r.integers(-128, 128, (COLS, kb, 32))
            ed, E, md = r.integers(-18, -13, (COLS, kb)), r.integers(-3, 4, (ROWS, kb)), r.integers(1024, 2048, (COLS, kb))
            if kind == 'integers':                                           # whole blocks at the largest magnitudes, sums above 2^24
                a = np.where(r.random((ROWS, kb, 1)) < .3, r.choice([-16384, 16384], a.shape), a)
                q = np.where(r.random((COLS, kb, 1)) < .3, r.choice([-128, 127], q.shape), q)
            if kind == 'exponents':
                ed, E = r.integers(-24, -8, (COLS, kb)), r.integers(-12, 12, (ROWS, kb))
            if kind == 'cancelling':                                         # every second block undoes the one before, almost
                a[:, 1::2] = -a[:, 0::2]
                a[:, 1::2, 0] += r.integers(-3, 4, (ROWS, kb//2))
                a = a.clip(-16384, 16384)
                for v in (q, ed, E, md):
                    v[:, 1::2] = v[:, 0::2]
            if kind in ('powers', 'near powers'):                            # one power of two per block: ties and binade edges
                one_hot = np.arange(32) == r.integers(0, 32, (ROWS, kb, 1))
                rest = r.integers(-1, 2, a.shape)*(r.random(a.shape) < .05) if kind == 'near powers' else 0
                a = np.where(one_hot, r.choice([-1, 1], (ROWS, kb, 1))*2**r.integers(0, 15, (ROWS, kb, 1)), rest)
                q = r.choice([-1, 1], q.shape)*2**r.integers(0, 7, q.shape)
                md = np.maximum(2**r.integers(0, 11, (COLS, kb)) - (r.integers(0, 2, (COLS, kb)) if kind == 'near powers' else 0), 1)
            if kind == 'small':
                a = np.rint(a*2.0**-r.uniform(0, 14, (ROWS, kb, 1)))
                q = np.rint(q*2.0**-r.uniform(0, 7, (COLS, kb, 1)))
                md = r.integers(1, 2048, (COLS, kb))
            if kind == 'empty blocks':                                       # all-zero activations carry the contract's exponent -98
                a = a*(r.random((ROWS, kb, 1)) < .3)
                E = np.where((a == 0).all(2), -98, E)
            md = np.ascontiguousarray(md*r.choice([-1, 1], md.shape), np.int16)
            a, q = np.ascontiguousarray(a.reshape(ROWS, -1), np.int16), np.ascontiguousarray(q.reshape(COLS, -1), np.int8)
            ed, E, out = np.ascontiguousarray(ed, np.int32), np.ascontiguousarray(E, np.int64), np.empty((ROWS, COLS), f32)
            for ieee in (0, 1):
                total[ieee] += run(lib, a, q, md, ed, E, (0, 0), ieee, out)
        return total
    report['extremes'] = {}
    for kind, total in zip(kinds, pool.map(one, kinds)):
        report['extremes'][kind] = dict(npu_adder=dict(zip(STATS, total[0].tolist())), ieee_adder=dict(zip(STATS, total[1].tolist())))
        print(f'{kind:13} {total[0][0]/1e6:5.0f} M steps: different {total[0][1]} (NPU adder), {total[1][1]} (IEEE adder); redone {100*total[0][2]/total[0][0]:.2f} %', flush=True)
        assert not total[:, 1].any()


class TileLinear:
    """Takes the place of CpuLayer: every output comes from the tile program."""
    profile = {}

    def __init__(self, lib, pool):
        self.lib, self.pool, self.layers, self.shapes = lib, pool, 0, {}

    def __call__(self, x, q, d, bias, 자리수=2, **_):
        digits, E = C.자리로(x, 2)
        act = np.ascontiguousarray(digits[0] + 256*digits[1], np.int16)
        fraction, exponent = np.frexp(d)
        md, ed = np.ascontiguousarray(np.rint(np.ldexp(fraction, 11)), np.int16), np.ascontiguousarray(exponent - 11, np.int32)
        q, E, out = np.ascontiguousarray(q, np.int8), np.ascontiguousarray(E, np.int64), np.empty((len(x), len(q)), f32)
        tiles = [(r, c) for r in range(0, len(x), ROWS) for c in range(0, len(q), COLS)]
        stats = sum(self.pool.map(lambda tile: run(self.lib, act, q, md, ed, E, tile, 0, out), tiles))
        self.layers += 1
        key = f'{q.shape[1]} -> {q.shape[0]}'
        self.shapes[key] = self.shapes.get(key, 0) + stats
        return C.더(out, np.asarray(bias, f32)[None])


def model(report, args, lib, pool):
    from cached_qwen import CachedQwen
    prompt = np.random.default_rng(407).integers(100, 30000, 256).tolist()[:64]     # the prompt of compare_systems.py
    recorded = json.loads((NEXT/'results/system-cpu-64.json').read_text(encoding='utf8'))['runs'][0]['hashes'][0]
    linear = TileLinear(lib, pool)
    start = time.perf_counter()
    logits = CachedQwen(R.GR.GGUF(str(args.model)), linear, quant_cache=True, context_capacity=64).step(prompt)
    same = hashlib.sha256(logits.tobytes()).hexdigest() == recorded
    rows = {}
    for shape, s in linear.shapes.items():
        rows[shape] = dict(zip(STATS, s.tolist()))
        print(f'{shape:15} {s[0]/1e6:4.0f} M steps, different {s[1]}; per block: lanes redone {s[2]/s[5]:.3f}, groups {s[3]/s[5]:.3f}, blocks with one {100*s[4]/s[5]:.1f} %', flush=True)
    report['model'] = dict(tokens=64, layers=linear.layers, logits_match_record=same, shapes=rows)
    print(f'{linear.layers} layers in {time.perf_counter() - start:.0f} s; logits as recorded: {same}', flush=True)
    assert same and not any(s['different'] for s in rows.values())


def cpu(report, args, lib, pool):
    g, report['cpu_ms'] = R.GR.GGUF(str(args.model)), {}
    for name in ('ffn_up', 'ffn_down'):
        _, q, d, _ = R.가중(g, f'blk.0.{name}.weight')
        x, zero = np.random.default_rng(619).standard_normal((256, q.shape[1])).astype(f32), np.zeros(len(q), f32)
        layers = {n: CpuLayer(n) for n in (1, 2, 4, 6, 8, 12, 16)}
        times, first = {n: [] for n in layers}, None
        for repeat in range(31):                                             # the first round warms up and is not counted
            for n, layer in layers.items():
                start = time.perf_counter()
                y = layer(x, q, d, zero, 자리수=2)
                elapsed = 1e3*(time.perf_counter() - start)
                first = y.copy() if first is None else first
                assert np.array_equal(first.view(np.uint32), y.view(np.uint32))
                if repeat:
                    times[n].append(elapsed)
        report['cpu_ms'][name] = {n: dict(median=statistics.median(v), min=min(v)) for n, v in times.items()}
        print(f'{name}, 256 rows, ms by threads:', ', '.join(f'{n}: {statistics.median(v):.2f}' for n, v in times.items()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parts = dict(adder=adder, lanes=lanes, cpu=cpu, extremes=extremes, model=model)
    parser.add_argument('--part', default='all', choices=(*parts, 'all'))
    parser.add_argument('--model', type=Path, default=ROOT/'빌드/npu/models/Qwen3-0.6B-Q8_0.gguf')
    parser.add_argument('--seconds', type=float, default=12, help='per kind of extreme input')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    name = platform.processor()
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            name = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    report = dict(complete=False, scope='PC stand-in, no NPU', cpu=name, tile=[ROWS, COLS],
                  sources={n: hashlib.sha256((HERE/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for n in SOURCES})
    lib = library()
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2)//2)) as pool:
        for part, check in parts.items():
            if args.part in (part, 'all'):
                check(report, args, lib, pool)
    report['complete'] = args.part == 'all'
    slug = re.sub('[^a-z0-9]+', '-', name.lower().replace('(r)', '').replace('(tm)', '')).strip('-')
    out = args.out or HERE/'results'/f"tile-on-pc-{slug}{'' if args.part == 'all' else '-' + args.part}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8', newline='\n')
    print('written:', out.name)


if __name__ == '__main__':
    main()
