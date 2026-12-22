"""Time estimate for exact_tile.cc on the NPU without running it: cycles read from the compiled assembly, and what one call costs.

    python -X utf8 count_cycles.py            PEANO_INSTALL_DIR must point at llvm-aie, the compiler MLIR-AIE uses

An AIE core issues one bundle (one line of assembly) per cycle, and the compiler writes every wait inside the core as a nop, so the lines can be
counted. The count leaves out memory stalls (two accesses to one bank in the same cycle; bounded below), waiting for input, and the driver.
How often lanes are redone and the CPU times come from results/tile-on-pc-*.json (check_tile.py), the call costs from the runs recorded in
next_stage/results. Everything is written to results/cycles.json.
"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent/'next_stage/results'
ROW_GROUPS, COL_GROUPS, CORES, CLOCK = 8, 3, 32, 1.8e9                      # tile 64 x 24; 8 x 4 cores at the NPU's highest clock
GROUPS = ROW_GROUPS*COL_GROUPS
LOOPS = ('products', 'scale', 'split', 'join', 'back')
SHAPES = {'attn q, k, v': (1024, 4096), 'attn_output': (2048, 1024), 'ffn_gate, ffn_up (each)': (1024, 3072), 'ffn_down': (3072, 1024)}


def assembly():
    compiler = Path(os.environ['PEANO_INSTALL_DIR'])/'bin'/('clang++.exe' if os.name == 'nt' else 'clang++')
    version = subprocess.run([str(compiler), '--version'], capture_output=True, text=True, check=True).stdout.split('\n')[0]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)/'exact_tile.s'
        subprocess.run([str(compiler), '--target=aie2p-none-unknown-elf', '-O2', '-std=c++20', '-DNDEBUG', '-S', '-o', str(out), str(HERE/'exact_tile.cc')], check=True)
        return version, out.read_text(encoding='utf8')


def functions(text):
    """name -> dict(bundles, loops): a loop is (first line, last line, rounds that the lines before and after it already did)"""
    out, labels, name = {}, {}, None
    for line in text.split('\n'):
        line = line.split('//')[0].rstrip()
        label = re.match(r'^([\w.$]+):', line)
        if label:
            if not label.group(1).startswith('.'):
                name = label.group(1)
                out[name] = []
            else:
                labels[label.group(1)] = len(out.get(name, []))
        elif name and line.strip() and not re.match(r'\s*\.', line):
            out[name].append(line.strip())
    result = {}
    for name, bundles in out.items():
        code = '\n'.join(bundles)
        starts, ends = re.findall(r'movxm\s+ls,\s*#([\w.$]+)', code), re.findall(r'movxm\s+le,\s*#([\w.$]+)', code)
        done = [int(n) for n in re.findall(r'add\.nc\s+lc,\s*\w+,\s*#-?(\d+)', code)]
        result[name] = dict(bundles=bundles, loops=[(labels[s], labels[e], n) for s, e, n in zip(starts, ends, done)])
    return result


def main():
    version, text = assembly()
    code = functions(text)
    memory = re.compile(r'(vlda|vldb|lda|ldb|vst|st)\b.*\[')

    def outside(name):
        f = code[name]
        return len(f['bundles']) - sum(last + 1 - first for first, last, _ in f['loops'])

    def cycles(name, *rounds):
        assert len(code[name]['loops']) == len(rounds), name
        return outside(name) + sum((last + 1 - first)*(n - done) for (first, last, done), n in zip(code[name]['loops'], rounds))
    part = {name: cycles(name, GROUPS) for name in LOOPS}
    part['the rest of block()'] = cycles('block', COL_GROUPS, ROW_GROUPS)
    block, stalls = sum(part.values()), 0
    for name in LOOPS:                                                       # as if all accesses of a cycle always hit one bank
        first, last, done = code[name]['loops'][0]
        per_cycle = [sum(bool(memory.match(op.strip())) for op in bundle.split(';')) for bundle in code[name]['bundles'][first:last + 1]]
        stalls += (GROUPS - done)*sum(max(0, n - 1) for n in per_cycle)
    scan = code['repair']['loops'][0]
    again = part['products'] + (scan[1] + 1 - scan[0])*GROUPS                # per block with a redone lane
    lane = outside('repair')                                                 # per redone lane: every line of repair() once, more than any path through it
    print(version)
    print('cycles per block of 64 rows x 24 columns:', ', '.join(f'{k} {v}' for k, v in part.items()), f'= {block}')

    checks = json.loads(sorted((HERE/'results').glob('tile-on-pc-*.json'))[0].read_text(encoding='utf8'))
    report = dict(compiler=version, tile=[8*ROW_GROUPS, 8*COL_GROUPS], cores=CORES, clock_hz=CLOCK, cycles=part, block=block, stalls_at_most=stalls, layers={})
    total = [0, 0]
    for name, (depth, outputs) in SHAPES.items():
        s = checks['model']['shapes'][f'{depth} -> {outputs}']
        redo = (s['blocks_redone']*again + s['lanes_redone']*lane)/s['blocks']
        blocks = -(-outputs//(8*COL_GROUPS)//8)*(depth//32)                  # 256 rows: each row of cores takes 64, each column of cores one tile of outputs
        ms = [blocks*(block + redo + extra)/CLOCK*1e3 for extra in (0, stalls)]
        times = 2 if 'each' in name else 1
        total = [t + 28*times*m for t, m in zip(total, ms)]
        cpu = checks['cpu_ms'].get({'ffn_down': 'ffn_down'}.get(name, 'ffn_up' if times == 2 else ''))
        best = min(((v['median'], int(k)) for k, v in cpu.items()), default=None) if cpu else None
        report['layers'][name] = dict(cycles=block + redo, ms=ms[0], ms_with_all_stalls=ms[1], cpu_ms=best and best[0], cpu_threads=best and best[1])
        print(f'{name:24} {block + redo:5.0f} cycles per block, 256 rows in {ms[0]:.2f} ms, {ms[1]:.2f} ms with every possible stall'
              + (f';  {checks["cpu"]}: {best[0]:.2f} ms with {best[1]} threads' if best else ''))
    report['model_256_rows_ms'] = total
    print(f'all 28 layers of Qwen3-0.6B, 256 rows: {total[0]:.0f} to {total[1]:.0f} ms')

    report['call'] = {}
    print('one of the 48 calls for ffn_up with 256 rows, ms (medians of the recorded runs):')
    for file, mode in (('transfer-diagnostic', 'plain'), ('retained-device', 'handle'), ('output-view', 'output_view')):
        runs = [r['stages'] for r in json.loads((RECORDS/f'{file}.json').read_text(encoding='utf8'))['runs'] if r['mode'] == mode]
        ms = lambda pick: median(pick(s) for s in runs)*1e3/48
        row = dict(prepare_run=ms(lambda s: s['dispatch_wait'] - s['runtime_wait_ns']/1e9),
                   rearrange=ms(lambda s: s['allocate_pad'] + s['pack_copy'] + s['output_copy'] + s['decode_replay'] + s['scatter'] + s['final_copy']),
                   sync=ms(lambda s: s['upload_sync'] + s['download_sync']), run=ms(lambda s: s['runtime_wait_ns']/1e9))
        report['call'][file] = row
        print(f'  {file:20}', ', '.join(f'{k} {v:.2f}' for k, v in row.items()))
    (HERE/'results/cycles.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
