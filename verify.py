"""Audit the release without importing the numerical search or proof stack."""

import ast
import hashlib
import json
import math
import re
import struct
from datetime import datetime
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OFFICIAL = {
    'bb84': ('1206979/9768329', '0.1198803', '0.130', 3, 811, 46485,
             '2f993e556119b6fbf9e925dfaa2c304331a1cd84cbe9d2061ad7697c2f618a10'),
    '2pauli': ('1569/12800', '0.1193415', '0.135', 2, 1195, 47020,
               '417bbac656fd44ca5f3c1009590ca5dfb3273c5dbc5a0368c356a63e29a0864f'),
}
FINITE = [
    ('bb84', 600, '0.1295477', 192, 846),
    ('bb84', 900, '0.1301374', 192, 5524),
    ('bb84', 1200, '0.1301805', 192, 20231),
    ('bb84', 1500, '0.1304872', 208, 470),
    ('2pauli', 600, '0.1289707', 192, 1130),
    ('2pauli', 1000, '0.1293789', 192, 28168),
    ('2pauli', 1200, '0.1298827', 224, 6617),
]
LIMIT = [('bb84', 1500, '0.130925', '0.1304872', 442),
         ('2pauli', 1200, '0.130570', '0.1299787', 397)]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest():
    files = {}
    for path in ROOT.rglob('*'):
        name = path.relative_to(ROOT).as_posix()
        if name == '.git' or name.startswith('.git/'):
            continue
        require(not path.is_symlink(), f'symlink: {name}')
        if not path.is_dir() and name != 'SHA256SUMS':
            require(path.is_file(), name)
            files[name] = digest(path)
    expected = ''.join(f'{files[name]}  {name}\n' for name in sorted(files))
    require((ROOT/'SHA256SUMS').read_bytes() == expected.encode(), 'manifest or file set differs')
    return len(files)


def norm_check(values, label):
    squared = sum(Fraction(value)**2 for value in values)
    require(abs(squared-1) < Fraction(1, 10**14), label)
    return squared


def check_submission():
    directory = ROOT/'submission'
    require({path.name for path in directory.iterdir()} == {ch+'.json' for ch in OFFICIAL}, 'submission contents')
    raw = (ROOT/'results/official_check_output.txt').read_bytes()
    require(raw.splitlines(keepends=True)[-1] == (ROOT/'results/verdict.json').read_bytes(), 'verdict line')
    verdict = json.loads(raw.splitlines()[-1])
    require(verdict['valid'] is True and verdict['level'] == 'A' and verdict['milestone'] == 'L2'
            and verdict['records_version'] == '59241df312c0' and verdict['channels'].keys() == OFFICIAL.keys(), 'verdict')
    score = Fraction(15)
    for channel, (noise, record, bar, weight, lower, upper, expected) in OFFICIAL.items():
        path = directory/(channel+'.json')
        require(digest(path) == expected, path)
        state = json.loads(path.read_bytes())
        point = Fraction(state['q'])
        require(set(state) == {'n', 'q', 'rows'} and state['n'] == 64 and len(state['rows']) == 2
                and str(point) == state['q'] == noise and point.denominator <= 10**7, path)
        rows = []
        for row in state['rows']:
            require(len(row) == 65, path)
            for index, pair in enumerate(row):
                require(len(pair) == 2 and all(type(item) is float and math.isfinite(item) for item in pair)
                        and pair[1-index%2] == 0, path)
            rows.append([Fraction(item) for pair in row for item in pair])
        norm_check(rows[0]+rows[1], path)
        gram = [sum(item**2 for item in row) for row in rows]
        require(gram[0]*gram[1] > sum(left*right for left,right in zip(*rows))**2, 'rank')
        result = verdict['channels'][channel]
        gain = point-Fraction(record)
        require(result['q'] == noise and result['n'] == 64 and result['rank_bound'] == 2
                and result['route'] == 'interval' and Fraction(result['gain_over_record']) == gain
                and Fraction(result['ic_lower']) == Fraction(lower, 10**15)
                and Fraction(result['ic_upper']) == Fraction(upper, 10**15), channel)
        score += weight*gain/(Fraction(bar)-Fraction(record))
    require(str(score) == verdict['exact_score'] and float(score) == verdict['score'], 'score')


def check_array(path, size, width):
    raw = path.read_bytes()
    require(raw[:8] == b'\x93NUMPY\x01\x00', path)
    offset = 10 + int.from_bytes(raw[8:10], 'little')
    header = ast.literal_eval(raw[10:offset].decode('ascii').strip())
    require(header == {'descr': '<f8', 'fortran_order': False, 'shape': (2, size+1)}, path)
    values = struct.unpack_from(f'<{2*(size+1)}d', raw, offset)
    require(len(raw) == offset+len(values)*8, path)
    for slot in range(2):
        row = values[slot*(size+1):(slot+1)*(size+1)]
        require(any(row) and all(math.isfinite(value) and (not value or (index < width and index%3 == slot))
                                 for index, value in enumerate(row)), path)
    norm_check(values, path)


def ball(text):
    center, radius = map(Fraction, text.split(' +/- '))
    require(radius >= 0, 'negative radius')
    return center-radius, center+radius


def check_log(log, header, cutoff, size, floor):
    lines = log.read_text().splitlines()
    if size:
        require(lines[:2] == [f'cutoff {cutoff}', header], log)
        expected = list(range(0, size//2+1, 10))
        require([int(line.split()[0]) for line in lines[2:-1]] == expected, log)
    else:
        require(lines[:-1] == ['limit '+header, 'width 240'], log)
    match = re.fullmatch(r'Ic \[([^\]]+)\] positive True trace \[([^\]]+)\]' +
                         (r' seconds [0-9.]+' if size else ''), lines[-1])
    require(match, log)
    lower, upper = ball(match[1])
    mass, top = ball(match[2])
    require(Fraction(floor, 10**14) < lower <= upper < 1 and Fraction('0.99') < mass <= 1 and top < Fraction('1.01'), log)


def check_certificates():
    directory = ROOT/'high_n'
    expected = set()
    for channel, size, point, cutoff, floor in FINITE:
        path = directory/'finite'/f'{channel}-{size}-{point}-wide.npy'
        check_array(path, size, cutoff)
        header = f'{channel} {point} finite/{path.name} {digest(path)} 224'
        check_log(path.with_suffix('.log'), header, cutoff, size, floor)
        expected.update([path, path.with_suffix('.log')])
    for channel, size, point, seed, floor in LIMIT:
        path = directory/'limit'/f'{channel}-{size}-{seed}.npy'
        log = directory/'limit'/f'{channel}-{point}.log'
        check_array(path, size, 240)
        check_log(log, f'{channel} {point} limit/{path.name} {digest(path)} 224', 240, None, floor)
        expected.update([path, log])
    require(set(directory.rglob('*.log')) | set(directory.rglob('*.npy')) == expected, 'certificate inventory')


def main():
    count = check_manifest()
    check_submission()
    check_certificates()
    events = [json.loads(line) for line in (ROOT/'trace/solver_trace.jsonl').read_text().splitlines()]
    times = [datetime.fromisoformat(event['timestamp'].replace('Z','+00:00')) for event in events]
    require(times == sorted(times) and {event['stage'] for event in events} == {1,2,3}, 'trace chronology')
    print(f'PASS: {count} hashes, A/L2, {len(FINITE)} finite and {len(LIMIT)} limiting logs, {len(events)} events')


if __name__ == '__main__':
    main()
