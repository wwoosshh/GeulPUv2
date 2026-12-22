"""Bits and time of cpu_layer.c next to the existing code, on the machine it runs on.

    cpu_layer.ps1 -Mode build
    cpu_layer.ps1 -Mode all          a few minutes on a laptop; -Npu puts the NPU path into the layer table,
                                     -Lengths '16,64,256' adds the longest request of compare_systems.py

Parts   rule    the CPU's fused multiply-add against geul_fma in post.c
        shapes  small shapes, both digit counts, extreme exponents, against the contract reference
        layer   real FFN layers, time per path; every measured output is compared with the contract reference
        model   whole requests; logits are compared with the hashes recorded in results/system-cpu-*.json
Results go to results/cpu-layer-<cpu name>.json with the hashes of the sources and libraries that produced them.
"""
import argparse
import hashlib
import json
import platform
import re
import statistics
import sys
import time
import winreg
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from native_post import HERE, ROOT, C, NativePost
from parallel_post import ParallelPost
from cpu_linear import CpuLinear
from cpu_layer import CpuLayer, VectorPost, library
sys.path.insert(0, str(ROOT/'시험'))
import 참조7B as R

f32 = np.float32


def same_bits(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def rule(report, args):
    old, new = NativePost().lib, library()

    def batch(seed):
        r, n = np.random.default_rng(seed), 1 << 21
        kind = ('any bit pattern', 'nearly cancelling', 'around 2^-126', 'halfway cases')[seed % 4]
        if seed % 4 == 0:
            a, b, c = (r.integers(0, 1 << 32, n, dtype=np.uint32).view(f32).copy() for _ in range(3))
        elif seed % 4 == 1:
            a, b = (np.ldexp(r.uniform(1, 2, n), r.integers(-40, 40, n)).astype(f32) for _ in range(2))
            c = ((-(a.astype(np.float64)*b)).astype(f32).view(np.uint32) + r.integers(-3, 4, n).astype(np.uint32)).view(f32)
        elif seed % 4 == 2:
            a, b = (np.ldexp(r.uniform(-2, 2, n), r.integers(-70, -56, n)).astype(f32) for _ in range(2))
            c = np.ldexp(r.uniform(-2, 2, n), r.integers(-130, -124, n)).astype(f32)
        else:
            a, b = ((1 + r.integers(0, 4096, n)*2.0**-12).astype(f32) for _ in range(2))
            c = np.ldexp(1 + r.integers(0, 1 << 23, n)*2.0**-23, r.integers(-2, 26, n)).astype(f32)*r.choice([-1, 1], n).astype(f32)
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        a, b, c = a[ok].copy(), b[ok].copy(), c[ok].copy()
        different = 0
        for ftz in (0, 1):
            x, y = np.empty_like(a), np.empty_like(a)
            old.geul_fma(*(v.ctypes.data for v in (a, b, c, x)), a.size, ftz)
            new.geul_fma_vec(*(v.ctypes.data for v in (a, b, c, y)), a.size, ftz)
            different += int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32)))
        return kind, 2*a.size, different

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(batch, range(32)))
    report['rule'] = {k: dict(cases=sum(r[1] for r in rows if r[0] == k), different=sum(r[2] for r in rows if r[0] == k)) for k in dict.fromkeys(r[0] for r in rows)}
    print('rounding rule:', f"{sum(r[1] for r in rows):,} cases,", 'different', sum(r[2] for r in rows), flush=True)
    assert not any(r[2] for r in rows)


def shapes(report, args):
    r, checks = np.random.default_rng(7), 0
    layers, posts = [CpuLayer(w) for w in (1, 3, 4)], [VectorPost(w) for w in (1, 4)]
    for m, n, k in ((1, 7, 32), (2, 16, 64), (5, 1031, 96), (3, 2049, 160), (67, 40, 32), (16, 1024, 3072)):
        for digits in (1, 2):
            for exponent in (-126, -98, 0, 100):
                x = np.ldexp(r.uniform(-1, 1, (m, k)).astype(f32), exponent).astype(f32)
                x[0, :32] = 0                                         # an all-zero block
                q = r.integers(-128, 128, (n, k), dtype=np.int8)
                d = np.ldexp(r.uniform(-1, 1, (n, k//32)).astype(f32), -max(0, exponent)).astype(f32)
                bias = r.uniform(-1, 1, n).astype(f32)*f32(2.0**min(0, exponent))
                reference = C.행렬곱블라스(x, q, d, bias, 자리수=digits)
                D, e = C.자리로(x, digits)
                sums = np.einsum('jmbi,nbi->jmbn', D.reshape(digits, m, k//32, 32), q.reshape(n, k//32, 32).astype(np.int64))
                total = (sums[0] + (256*sums[1] if digits == 2 else 0)).astype(np.int32)
                wide = np.zeros((m + 1, k//32, n + 5), np.int32)
                wide[:m, :, :n] = total                               # the NPU path hands over a slice of a wider array
                for f in layers:
                    assert same_bits(reference, f(x, q.copy(), d.copy(), bias, 자리수=digits)), (m, n, k, digits, exponent)
                for f in posts:
                    assert same_bits(reference, C.더(f(wide[:m, :, :n], e, d, digits), bias[None])), (m, n, k, digits, exponent)
                checks += len(layers) + len(posts)
    for f in layers + posts:
        f.close()
    report['shapes'] = dict(checks=checks, different=0)
    print('small shapes and extreme exponents: bits equal in all', checks, 'checks', flush=True)


def layer(report, args):
    g = R.GR.GGUF(str(args.model))
    r, rows = np.random.default_rng(619), []
    linear, post, vector = CpuLinear(4), ParallelPost(4), VectorPost(4)
    paths = {'CPU, existing': linear, 'CPU, vector': CpuLayer(4)}
    if args.npu:
        from adaptive_output_view import AdaptiveOutputViewDevice
        from joined_prefill import JoinedPrefill
        device = AdaptiveOutputViewDevice()
        for name, finalizer in (('NPU + existing accumulation', post), ('NPU + vector accumulation', vector)):
            paths[name] = JoinedPrefill(device, finalizer=finalizer, finalizer_executor=ThreadPoolExecutor(1))
    for operation in ('ffn_up', 'ffn_down'):
        _, q, d, _ = R.가중(g, f'blk.0.{operation}.weight')
        n, k = q.shape
        zero = np.zeros(n, f32)
        for m in (16, 64, 256):
            x = r.standard_normal((m, k)).astype(f32)
            reference = C.행렬곱블라스(x, q, d, zero, 자리수=2)
            D, e = C.자리로(x, 2)
            D, sums = np.ascontiguousarray(D, np.int8), np.empty((m, k//32, n), np.int32)
            linear.lib.geul_cpu_dot(D.ctypes.data, q.ctypes.data, sums.ctypes.data, m, n, k//32, 2)
            calls = {name: (lambda f=f: f(x, q, d, zero, 자리수=2)) for name, f in paths.items()}
            calls['accumulation only, existing'] = lambda: post(sums, e, d, 2)
            calls['accumulation only, vector'] = lambda: vector(sums, e, d, 2)
            seconds = {name: [] for name in calls}
            for repeat in range(args.repeats + 1):                    # the first round warms up and is not counted
                order = list(calls)
                order = order[repeat % len(order):] + order[:repeat % len(order)]
                for name in order:
                    start = time.perf_counter()
                    y = calls[name]()
                    elapsed = time.perf_counter() - start
                    assert same_bits(reference, C.더(y, zero[None])), (operation, m, name)
                    if repeat:
                        seconds[name].append(elapsed)
            for name, v in seconds.items():
                rows.append(dict(operation=operation, rows=m, outputs=n, depth=k, path=name, median_ms=statistics.median(v)*1e3,
                                 min_ms=min(v)*1e3, max_ms=max(v)*1e3, repeats=len(v)))
                print(f"{operation:8} {m:4} rows  {name:32} {rows[-1]['median_ms']:9.2f} ms  ({rows[-1]['min_ms']:.2f} - {rows[-1]['max_ms']:.2f})", flush=True)
    report['layer'] = dict(threads=4, different=0, rows=rows)


def model(report, args):
    from cached_qwen import CachedQwen
    g, rows = R.GR.GGUF(str(args.model)), []
    prompt = np.random.default_rng(407).integers(100, 30000, 256).tolist()          # the prompt of compare_systems.py
    for name in args.paths.split(','):
        net = CachedQwen(g, dict(existing=CpuLinear, vector=CpuLayer)[name](4), quant_cache=True, context_capacity=260)
        first = net.step(prompt[:3])
        net.step([int(first.argmax())])
        for length in map(int, args.lengths.split(',')):
            recorded = json.loads((HERE/f'results/system-cpu-{length}.json').read_text(encoding='utf8'))['runs'][0]['hashes']
            net.reset()
            start = time.perf_counter()
            y = net.step(prompt[:length])
            total, split = time.perf_counter() - start, dict(net.last_profile)
            hashes, decode = [hashlib.sha256(y.tobytes()).hexdigest()], []
            for _ in range(3):
                start = time.perf_counter()
                y = net.step([int(y.argmax())])
                decode.append(time.perf_counter() - start)
                hashes.append(hashlib.sha256(y.tobytes()).hexdigest())
            rows.append(dict(length=length, path=name, prompt_seconds=total, linear_seconds=split['linear_seconds'],
                             attention_seconds=split['attention_seconds'], rest_seconds=total-split['linear_seconds']-split['attention_seconds'],
                             decode_seconds=decode, logits_match_record=hashes == recorded))
            print(f"{length:4} tokens  {name:9} prompt {total:7.2f} s = linear {split['linear_seconds']:.2f} + attention {split['attention_seconds']:.2f}"
                  f" + rest {rows[-1]['rest_seconds']:.2f};  logits as recorded: {hashes == recorded}", flush=True)
            assert hashes == recorded, 'logits differ from results/system-cpu-*.json'
    report['model'] = rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', default='all', choices=('rule', 'shapes', 'layer', 'model', 'all'))
    parser.add_argument('--model', type=Path, default=ROOT/'빌드/npu/models/Qwen3-0.6B-Q8_0.gguf')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--lengths', default='16,64')
    parser.add_argument('--paths', default='existing,vector')
    parser.add_argument('--npu', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    names = ('cpu_layer.c', 'cpu_layer.py', 'check_cpu_layer.py', 'post.c', 'cpu_dot.c', 'cpu_linear.py', 'parallel_post.py', 'joined_prefill.py', 'cached_qwen.py')
    report = dict(complete=False, cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                  sources={n: hashlib.sha256((HERE/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for n in names},
                  libraries={n: hashlib.sha256((ROOT/'빌드/npu/next-stage'/n).read_bytes()).hexdigest() for n in ('cpu_layer.dll', 'post.dll', 'cpu_dot.dll')})
    print(cpu, flush=True)
    for name, part in (('rule', rule), ('shapes', shapes), ('layer', layer), ('model', model)):
        if args.part in (name, 'all'):
            part(report, args)
    report['complete'] = True
    out = args.out or HERE/'results'/f"cpu-layer-{re.sub('[^a-z0-9]+', '-', cpu.lower().replace('(r)', '').replace('(tm)', '')).strip('-')}.json"
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8', newline='\n')
    print('written:', out.name)


if __name__ == '__main__':
    main()
