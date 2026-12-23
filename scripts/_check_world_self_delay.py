import os

import numpy as np
import soundfile as sf

base = "/mnt/d/自研模型/accent-conversion"
y0, sr0 = sf.read(os.path.join(base, "my_shadowing_16k/s01.wav"), dtype="float64")
if y0.ndim > 1:
    y0 = y0.mean(axis=1)
print("original peak %.4f rms %.4f" % (np.abs(y0).max(), np.sqrt((y0 ** 2).mean())))

for name in ("psola_self", "world_self", "psola_current", "world_current"):
    y, sr = sf.read(os.path.join(base, "samples/s01_variants", name + ".wav"),
                    dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    print("%-14s peak %.4f rms %.4f  n=%d" % (name, np.abs(y).max(),
                                             np.sqrt((y ** 2).mean()), len(y)))
    # cross-correlation lag (over +-2000 samples) on a 1 s window at t=3..4s
    a = y0[int(3 * sr):int(4 * sr)]
    b = y[int(3 * sr):int(4 * sr)]
    for lag in range(-800, 801, 1):
        pass
    # FFT-based cross-correlation
    A = np.fft.rfft(a)
    B = np.fft.rfft(b)
    cc = np.fft.irfft(A * np.conj(B))
    lag = int(np.argmax(cc))
    if lag > len(a) // 2:
        lag -= len(a)
    # normalized xcorr at that lag
    if lag >= 0:
        aa = a[:len(a) - lag]; bb = b[lag:]
    else:
        aa = a[-lag:]; bb = b[:len(b) + lag]
    ncc = float(np.corrcoef(aa, bb)[0, 1]) if len(aa) > 100 else float("nan")
    print("   best lag %d samples = %.2f ms   xcorr %.3f" % (lag, lag / sr * 1000, ncc))
