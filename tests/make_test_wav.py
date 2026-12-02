"""Synthetic 20 s stereo test: 0-8 s quiet 220 Hz sine (both ch); 8-20 s louder multi-tone
(L: 330+660 Hz, R: 440+880 Hz, different) plus 120 BPM clicks (L clicks, R slightly quieter)."""
import numpy as np, soundfile as sf, sys
sr = 44100; t = np.arange(20 * sr) / sr
L = np.zeros_like(t); R = np.zeros_like(t)
q = t < 8
L[q] = R[q] = 0.05 * np.sin(2 * np.pi * 220 * t[q])
l = ~q; tt = t[l]
L[l] = 0.25 * np.sin(2*np.pi*330*tt) + 0.15 * np.sin(2*np.pi*660*tt)
R[l] = 0.25 * np.sin(2*np.pi*440*tt) + 0.15 * np.sin(2*np.pi*880*tt)
rng = np.random.default_rng(0)
click = rng.standard_normal(int(0.01 * sr)) * np.exp(-np.linspace(0, 8, int(0.01 * sr)))
for bt in np.arange(8.0, 20.0, 0.5):  # 120 BPM
    i = int(bt * sr); L[i:i+len(click)] += 0.5 * click; R[i:i+len(click)] += 0.4 * click
sf.write(sys.argv[1] if len(sys.argv) > 1 else "test.wav", np.stack([L, R], 1) * 0.9, sr, subtype="PCM_16")
