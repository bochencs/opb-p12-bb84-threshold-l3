"""Reconstruct the rounded Z coordinates from the final Y checkpoints."""

import json
import sys
from pathlib import Path

import numpy as np

from search import rotation


def export(destination):
    source = Path(__file__).resolve().parent
    destination.mkdir(parents=True, exist_ok=False)
    transform = rotation(64).conj()
    for channel, point in [('bb84', '1206979/9768329'), ('2pauli', '1569/12800')]:
        array = np.load(source/'seeds'/f'{channel}-64.npy', allow_pickle=False)
        amplitudes = array.reshape(2, 65) @ transform
        rows = np.stack([amplitudes.real, amplitudes.imag], axis=-1)
        record = dict(n=64, q=point, rows=rows.tolist())
        (destination/f'{channel}.json').write_text(json.dumps(record))


if __name__ == '__main__':
    export(Path(sys.argv[1]))
