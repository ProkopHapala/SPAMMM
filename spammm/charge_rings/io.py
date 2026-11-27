"""Generic bias-stack I/O for spammm.charge_rings.

No experiment layout — callers pass explicit paths and voltage labels.
Text-map directories encode the label in the filename ('<integer_mV>mv.txt');
TIFF frames have no labels, so the caller supplies (or accepts index) labels;
npz files use explicit image/voltage keys.
"""
from pathlib import Path

import numpy as np


def load_txt_stack(path):
    """(volts[V], imgs (n,H,W)) from a dir of '<mV>mv.txt' maps.

    Keeps the longest contiguous run at the median voltage step — stray
    orphan maps at other biases are skipped. A single file is returned as
    a one-frame stack. Memory: n*H*W*8 B."""
    files = sorted(Path(path).glob('*mv.txt'), key=lambda p: int(p.stem[:-2]))
    if not files:
        raise FileNotFoundError(f'No *mv.txt maps in {path}')
    if len(files) == 1:
        return np.array([int(files[0].stem[:-2]) / 1000.]), np.loadtxt(files[0])[None]
    mvs = np.array([int(p.stem[:-2]) for p in files])
    step = float(np.median(np.diff(mvs)))
    runs = np.split(files, np.flatnonzero(np.diff(mvs) != step) + 1)
    files = max(runs, key=len)
    volts = np.array([int(p.stem[:-2]) for p in files]) / 1000.
    return volts, np.array([np.loadtxt(f) for f in files])


def load_tif_stack(path, volts=None):
    """(volts, imgs (n,H,W) float32) from a multi-frame TIFF.

    volts: one label per frame; default = frame index. Bias programs are
    acquisition-specific — pass them explicitly when known."""
    import tifffile
    imgs = tifffile.imread(str(path)).astype(np.float32)
    if imgs.ndim == 2:
        imgs = imgs[None]
    if volts is None:
        volts = np.arange(len(imgs), dtype=float)
    volts = np.asarray(volts, dtype=float)
    if len(volts) != len(imgs):
        raise ValueError('One voltage label per TIFF frame required')
    return volts, imgs


def load_npz_stack(path, image_key='images', voltage_key='volts'):
    """(volts, imgs (n,H,W)) from an explicit-key npz bias stack.

    The npz schema is deliberately generic: one image cube and one voltage
    label per frame. Experiment-specific voltage conversions must be done by
    the caller before fitting."""
    z = np.load(path)
    if image_key not in z or voltage_key not in z:
        raise KeyError(f'{path} must contain {image_key!r} and {voltage_key!r}; keys={list(z.keys())}')
    imgs = np.asarray(z[image_key], dtype=np.float32)
    volts = np.asarray(z[voltage_key], dtype=float)
    if imgs.ndim != 3 or len(volts) != len(imgs):
        raise ValueError(f'expected imgs (nV,H,W) and one voltage per frame, got {imgs.shape} and {volts.shape}')
    return volts, imgs
