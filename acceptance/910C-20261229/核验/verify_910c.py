"""Check the shared acceptance workbooks against the 910C archives (Python 3.10+, openpyxl)."""
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ('FA2', 'FA3', 'FA4')
LABELS = {
    'Compute Bound': 'Compute Bound',
    'Memory Bound': 'Memory Bound',
    'latency bound:compute caused': 'Latency Bound (Compute)',
    'latency bound:memory caused': 'Latency Bound (Memory)',
    'latency bound:pipeline caused': 'Latency Bound (Pipeline)',
}


def index(archive, filename, size):
    with archive.open(filename) as src:
        rows = list(csv.DictReader(io.TextIOWrapper(src, encoding='utf-8-sig')))
    data = {(int(r['report_id']), r['op']): r for r in rows}
    assert len(rows) == len(data) == size
    return data


def check_sheets():
    # Original sheet XML from the 950PR archive at commit 4565297.
    original = {
        '逐 case 测试结果.xlsx': {
            'sheet2.xml': 'd1f7dabd4a999dc45ec9c5f854e6bb6870b5ad397b88339c0b86e6fcfde82a16',
            'sheet3.xml': '7f017898d6bc3f9869b245ea113d3c38f1313ffe574db4a5e958fbbfcb9968aa',
        },
        '输入 case 详细参数.xlsx': {
            'sheet1.xml': '8a85b4a04ccdcb00482f701c8ec2c2bca2a35e8ec324f95f395fa90c220df710',
        },
    }
    for name, hashes in original.items():
        with ZipFile(ROOT.parent / name) as book:
            assert book.testzip() is None
            for part, expected in hashes.items():
                assert hashlib.sha256(book.read('xl/worksheets/' + part)).hexdigest() == expected


def check_inputs(cases, perf):
    book = load_workbook(ROOT.parent / '输入 case 详细参数.xlsx', read_only=True)
    try:
        local = book['910C'].values
        remote = book['950PR'].values
        assert next(local)[:31] == next(remote)[:31]
        for i, (params, row, prior) in enumerate(zip(cases, local, remote, strict=True), 1):
            assert row[:31] == prior[:31], (i, 'shared inputs')
            assert row[1] == i and row[22] == params['uid'] and row[23] == params['config_id']
            assert row[12] == params['block_size'] and row[13] == str(params['seed'])
            for j, op in enumerate(VERSIONS):
                raw = perf[i, op]
                assert row[31 + 5*j:36 + 5*j] == (
                    params['warmup'], int(raw['repeat']), int(raw['dev']), 0, raw['method']
                )
                assert int(row[29]) == int(raw['effective_flops']) and row[30] == int(raw['logical_bytes'])
    finally:
        book.close()


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15)


def check_results(cases, perf, scores):
    book = load_workbook(ROOT.parent / '逐 case 测试结果.xlsx', read_only=True)
    rows = book['910C'].values
    titles = next(rows)
    assert titles == next(book['950PR'].values) and len(titles) == 43
    levels, bounds = Counter(), Counter()
    try:
        for i, params in enumerate(cases, 1):
            base = perf[i, params['baseline']]
            for op in VERSIONS:
                p, q, row = perf[i, op], scores[i, op], next(rows)
                assert all(r['uid'] == params['uid'] and r['stage'] == params['stage']
                           and r['baseline'] == params['baseline'] for r in (p, q, base))
                assert row[:5] == ('KVCache' if p['suite'] == 'kvcache' else 'Forward', i, 'v' + op[-1],
                                   '—' if params['mode'] == 'attention' else params['mode'].title(),
                                   'Causal' if params['causal'] else 'No Causal')
                assert row[5] == p['top_field'] and close(row[6], p['top_fraction'])
                assert row[7] == LABELS[p['bound']] and row[10] == params['baseline']
                metric = 'mfu' if float(p['mfu']) > float(p['mbu']) else 'mbu'
                assert row[8] == metric.upper() and close(row[9], p[metric]) and close(row[11], base[metric])
                assert close(row[12], row[9]/row[11]) and close(row[13], p['speedup'])
                assert close(row[12], row[13]) and close(row[13], row[16]/row[15])
                assert close(row[15]*1000, p['us']) and close(row[16]*1000, base['us']) and row[16] == row[17]
                assert row[14] == q['level'] and q['L0'] == 'True'
                for start, prefix in ((18, ''), (25, 'fa_'), (29, 'base_')):
                    for j, field in enumerate(['mare', 'mere', 'rmse']):
                        assert close(row[start+j], q[prefix+field])
                assert row[21:25] == (None, '不考核', '抽样通过', 'PASS')
                assert row[28] is None and row[32] is None
                for k, value in zip(titles[33:], row[33:], strict=True):
                    if k == 'aic_mte3_ratio':
                        assert value is None
                    else:
                        assert close(value, p[k]) and 0 <= value <= 1
                levels[row[14]] += 1
                bounds[row[7]] += 1
        assert next(rows, None) is None
        assert levels == {'L2': 19418, 'L1': 22}
        assert bounds == {'Memory Bound': 1694, 'Latency Bound (Compute)': 12575,
                          'Latency Bound (Memory)': 4478, 'Latency Bound (Pipeline)': 693}
        print('910C', sum(levels.values()), dict(levels), dict(bounds))
    finally:
        book.close()


def main():
    if not __debug__:
        raise RuntimeError('Enable Python assertions to run verification.')
    check_sheets()
    with ZipFile(ROOT / '性能/910性能证据-Roofline.zip') as archive:
        raw = archive.read('manifest.json')
        assert raw == (ROOT / 'manifest.json').read_bytes()
        assert archive.read('910性能结果-Roofline.xlsx') == (ROOT / '性能/910性能结果-Roofline.xlsx').read_bytes()
        cases = json.loads(raw)['cases']
        assert len(cases) == len({m['uid'] for m in cases}) == 6480
        perf = index(archive, 'performance.csv', 25920)
    with ZipFile(ROOT / '精度/910精度证据.zip') as archive:
        assert archive.read('910精度结果.xlsx') == (ROOT / '精度/910精度结果.xlsx').read_bytes()
        scores = index(archive, 'scores.csv', 19440)
    check_inputs(cases, perf)
    print('Shared inputs', len(cases))
    check_results(cases, perf, scores)


if __name__ == '__main__':
    main()
