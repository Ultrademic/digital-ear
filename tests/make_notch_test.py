#!/usr/bin/env python3
"""Make test signals for the v1.4 gap detector.
  notch_2k_15db.wav : 24 s stereo pink-noise bed (seeded) with a -15 dB peaking-EQ notch at 2000 Hz (RBJ biquad, Q=3)
  notch_brick_15db.wav : same bed with a -15.0 dB spectral-domain notch exactly over the 2 kHz 1/3-octave band edges (1782-2245 Hz)
  pink_flat.wav     : the same bed with no notch (control: must report no gap)
Usage: make_notch_test.py OUTDIR
"""
import sys, os
import numpy as np
import scipy.signal as sps
import soundfile as sf

SR = 44100
def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / np.sqrt(np.mean(x ** 2))

def rbj_peaking(f0, gain_db, q, sr=SR):
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / sr; al = np.sin(w) / (2 * q); c = np.cos(w)
    b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]

def main(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1234)
    n = SR * 24
    L, R = pink(n, rng), pink(n, rng)
    bed = np.stack([L, R]) * 0.12            # about -18 dBFS RMS
    sf.write(os.path.join(out, "pink_flat.wav"), bed.T, SR, subtype="PCM_24")
    b, a = rbj_peaking(2000.0, -15.0, 3.0)
    notched = np.stack([sps.lfilter(b, a, bed[0]), sps.lfilter(b, a, bed[1])])
    sf.write(os.path.join(out, "notch_2k_15db.wav"), notched.T, SR, subtype="PCM_24")
    Xl = np.fft.rfft(bed, axis=1); f = np.fft.rfftfreq(n, 1 / SR)
    m = (f >= 2000 * 2 ** (-1 / 6)) & (f < 2000 * 2 ** (1 / 6))
    Xl[:, m] *= 10 ** (-15 / 20)
    sf.write(os.path.join(out, "notch_brick_15db.wav"), np.fft.irfft(Xl, n, axis=1).T, SR, subtype="PCM_24")
    print("wrote", out)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
