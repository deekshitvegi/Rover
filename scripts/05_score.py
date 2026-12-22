"""Original 30 s soundtrack, synthesised with numpy and timed to the edit.  python 05_score.py out.wav"""
import sys, wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
SR, DUR = 48000, 30.0; N = int(SR * DUR); t = np.arange(N) / SR; rng = np.random.default_rng(7)
fr = lambda f: (f - 1) / 24                                     # film frame -> seconds
S1, S2, S3, S4, S5, S6, S7 = [fr(x) for x in (1, 123, 231, 361, 449, 549, 623)]
mix = np.zeros((N, 2)); wet = np.zeros((N, 2))
flt = lambda x, f, k="low", o=2: sosfilt(butter(o, f, k, fs=SR, output="sos"), x, axis=0)
def env(pts): p = np.array(pts); return np.interp(t, p[:, 0], p[:, 1])
def put(x, at, g=1., pan=0., rev=.3):
    i = int(at * SR); n = min(len(x), N - i)
    if n <= 0: return
    s = x[:n, None] * np.array([np.sqrt(.5 * (1 - pan)), np.sqrt(.5 * (1 + pan))]) * g; mix[i:i + n] += s; wet[i:i + n] += s * rev
def pad(freqs, e, g, bright=700, rev=.6, vib=.12):
    for c in (0, 1):
        x = np.zeros(N)
        for f in freqs:
            for d in (-.35, .0, .31):
                ph = 2 * np.pi * f * (1 + d / 250) * t + rng.uniform(0, 6.28) + vib * np.sin(2 * np.pi * (.17 + .05 * d) * t + c)
                x += (np.sin(ph) + .45 * np.sin(2 * ph) + .22 * np.sin(3 * ph) + .10 * np.sin(5 * ph)) / len(freqs) / 3
        x = flt(x, bright) * e * g; mix[:, c] += x; wet[:, c] += x * rev
def boom(at, g, f0=62, f1=27, d=1.6, noise=.35):
    n = int(d * SR); u = np.arange(n) / SR; ph = 2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-u * 9)) / SR
    put(np.tanh(1.8 * np.sin(ph) * np.exp(-u * 2.6)) + noise * flt(rng.normal(size=n), 210) * np.exp(-u * 7) * 3, at, g, 0, .5)
def click(at, g, f=1900, d=.05, pan=0.): n = int(.25 * SR); u = np.arange(n) / SR; put((np.sin(2 * np.pi * f * u) * .4 + rng.normal(size=n)) * np.exp(-u / d * 4) , at, g, pan, .5)
# beds
pad([36.71, 55.0, 73.42], env([(0, 0), (2.5, .9), (S2 - .1, 1.), (S2 + .3, .35), (S3, .55), (S4, .6), (S5, .7), (S5 + 3.6, 1.), (S6, .5), (S7 - .2, .35), (S7 + .6, .10), (28.6, .5), (30, 0)]), .30, 420)
pad([146.8, 220.0, 293.7, 440.0], env([(0, 0), (S3 + 1.0, 0), (S3 + 3.6, .8), (S3 + 5.3, .35), (S4 + 2, .4), (S5 + .5, .55), (S5 + 3.0, 1.15), (S6 - .1, .7), (S6 + .5, .05), (30, 0)]), .11, 1500)
pad([174.6, 261.6, 349.2], env([(0, 0), (S5 + .6, 0), (S5 + 2.8, 1.), (S6 - .2, .5), (S6 + .4, 0), (30, 0)]), .085, 1700)
pad([146.8, 220.0, 329.6], env([(0, 0), (26.6, 0), (28.6, .9), (30, 0)]), .09, 1100)
pad([587.3, 622.3, 1174.7], env([(0, 0), (S6, 0), (S6 + 1.8, .5), (S7 - .3, .8), (S7 + .15, 0), (30, 0)]), .022, 2600)
# S1 riser into the abyss, then the drop
u = flt(rng.normal(size=N), [180, 900], "band") * env([(0, 0), (1.6, .02), (S2 - .15, 1.), (S2 + .1, 0), (30, 0)]) ** 1.7; mix += u[:, None] * .20; wet += u[:, None] * .12
boom(S2 - .10, .75, 70, 24, 2.6, .15)
# S2 ground impacts (felt, not heard) and ejecta patter
for f, g in ((25, .75), (76, .95), (103, .9)):
    at = S2 + (f - 1) / 24; boom(at, g); n = int(1.6 * SR); u = np.arange(n) / SR; put(flt(rng.normal(size=n) * (rng.random(n) < .012) * 6, [900, 5200], "band") * np.exp(-u * 2.4), at + .06, .20 * g, .2, .35)
    put(flt(rng.normal(size=n), [70, 340], "band") * np.exp(-((u - .10) / .13) ** 2), at, .5 * g, -.1, .2)
# S3 latches, hinge drives, settle, lights
for f, p in ((12, -.4), (20, .1), (27, .5)): click(S3 + (f - 1) / 24, .22, 900, .09, p); click(S3 + (f - 1) / 24 + .05, .12, 2400, .03, p)
v = env([(S3 + .45, 0), (S3 + 1.0, 1), (S3 + 3.4, 1.), (S3 + 4.3, 0)]); ph = 2 * np.pi * np.cumsum(88 + 34 * env([(S3, 0), (S3 + 2.2, 1), (S3 + 4.3, .2)])) / SR
sv = flt((np.sign(np.sin(ph)) * .3 + np.sin(ph * 6.02) * .25 + np.sin(ph * 11.9) * .12) * (1 + .3 * np.sin(2 * np.pi * 11 * t)), 1400) * v; mix += sv[:, None] * np.array([.055, .045]); wet += sv[:, None] * .03
for f in (92, 98, 106): boom(S3 + (f - 1) / 24, .22, 95, 48, .5, .5)
click(S3 + 111 / 24, .10, 3200, .02); click(S3 + 114 / 24, .12, 3000, .02)
# S4 wheels on regolith: cleats at 24 per turn
k = S4 + .02
while k < S5 + .2:
    n = int(.16 * SR); u = np.arange(n) / SR; put(flt(rng.normal(size=n), [260 + 200 * rng.random(), 2600 + 1200 * rng.random()], "band") * np.exp(-u * rng.uniform(28, 55)), k, .085 * rng.uniform(.6, 1.2), rng.uniform(-.5, .5), .12); k += rng.uniform(.035, .075)
mt = flt(np.sin(2 * np.pi * 131 * t + 1.6 * np.sin(2 * np.pi * 3.1 * t)) + .5 * np.sin(2 * np.pi * 262.6 * t), 700) * env([(S4 - .1, 0), (S4 + .2, 1), (S5 - .1, 1), (S5 + .3, 0)]); mix += mt[:, None] * .018
# pulse carries traverse -> rim
for j, at in enumerate(np.arange(S4, S6 - .4, .5)): boom(at, .16 + .02 * j, 58, 40, .45, .05)
# S6 tether creaks and falling grains
for at in S6 + np.array([.5, 1.35, 2.1, 2.75]): n = int(.5 * SR); u = np.arange(n) / SR; f = 170 + 60 * rng.random(); put(flt(np.sign(np.sin(2 * np.pi * np.cumsum(f * (1 + .25 * np.sin(2 * np.pi * 3 * u))) / SR)), [300, 1500], "band") * np.hanning(n) ** 2, at, .035, rng.uniform(-.4, .4), 1.0)
boom(S6, .55, 60, 26, 2.2, .1)
# S7 lamp strikes, hum, last note
for f, g in ((18, .22),): click(S7 + (f - 1) / 24, g, 2600, .025, -.2)
hm = (np.sin(2 * np.pi * 100 * t) + .4 * np.sin(2 * np.pi * 300 * t)) * env([(S7 + 17 / 24, 0), (S7 + 18 / 24, 1), (28.9, .8), (29.7, 0)]); mix += hm[:, None] * .010; boom(S7 + 17 / 24, .50, 55, 29, 3.0, .05)
# hall
n = int(3.2 * SR); ir = rng.normal(size=(n, 2)) * np.exp(-np.arange(n) / SR * 2.0)[:, None]; ir = flt(flt(ir, 5200), 90, "high"); ir /= np.sqrt((ir ** 2).sum(0))
for c in (0, 1): mix[:, c] += .42 * fftconvolve(wet[:, c], ir[:, c])[:N]
mix = flt(mix, 24, "high"); mix *= env([(0, 0), (.4, 1), (29.1, 1), (30, 0)])[:, None]; mix = np.tanh(mix / np.percentile(np.abs(mix), 99.7) * .82); mix *= .88 / np.abs(mix).max()
with wave.open(sys.argv[1], "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype("<i2").tobytes())
print("score", mix.shape, "peak %.2f rms %.3f" % (np.abs(mix).max(), mix.std()))
