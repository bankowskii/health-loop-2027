"""Original 24.5-second space-adventure cue with a legato Xenia vocal."""
import pathlib
import tempfile
import subprocess
import numpy as np
import soundfile as sf
import torch
import pyworld as pw

RATE = 48000
FRAME = 5.0
DURATION = 24.5
N = round(RATE * DURATION)
rng = np.random.default_rng(2027)
torch.set_num_threads(4)

def hz(note):
    return 440.0 * 2.0 ** ((note - 69) / 12.0)

def normalize(x):
    return x / max(float(np.max(np.abs(x))), 1e-8)

def envelope(n, attack=.07, release=.15):
    env = np.ones(n)
    a = min(n // 2, max(1, round(attack * RATE)))
    r = min(n // 2, max(1, round(release * RATE)))
    env[:a] = .5 - .5 * np.cos(np.linspace(0, np.pi, a))
    env[-r:] = .5 + .5 * np.cos(np.linspace(0, np.pi, r))
    return env

def mix_at(dest, src, start, gain):
    a = int(round(start * RATE))
    b = min(len(dest), a + len(src))
    if b > a:
        dest[a:b] += src[:b-a] * gain

# Twelve original bars in common time, 120 BPM. No existing soundtrack melody.
bars = [
    [(64,1),(67,1),(69,2)],
    [(71,1.5),(69,.5),(65,2)],
    [(62,1),(65,1),(67,1),(69,1)],
    [(72,1.5),(71,.5),(67,2)],
    [(69,1),(72,1),(74,2)],
    [(72,1),(69,1),(65,2)],
    [(67,1.5),(64,.5),(62,2)],
    [(65,1),(67,1),(71,2)],
    [(72,1),(74,1),(76,2)],
    [(74,1.5),(72,.5),(69,2)],
    [(67,1),(65,1),(69,2)],
    [(67,1),(64,1),(72,2)],
]
chords = [
    (48,55,60,64), (43,55,59,62), (50,57,62,65), (45,57,60,64),
    (53,60,65,69), (48,55,60,64), (50,57,62,65), (43,55,59,62),
    (48,55,60,64), (45,57,60,64), (53,60,65,69), (48,55,60,64),
]
beat = .5
with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    model_path = work / "v5_6_ru.pt"
    torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_6_ru.pt", str(model_path))
    model = torch.package.PackageImporter(str(model_path)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))

    # Recover the spectral timbre of real Xenia vowels, rather than pitch-shifting
    # a chain of chopped-up consonants. WORLD synthesizes one continuous sung line.
    candidates = []
    for phrase in ("Ля-а-а, ля-а-а, ля-а-а!", "А-а-а! Ля-а-а!"):
        with torch.inference_mode():
            x = model.apply_tts(text=phrase, speaker="xenia", sample_rate=RATE, put_accent=True, put_yo=True)
        x = np.ascontiguousarray(x.detach().cpu().numpy().reshape(-1), dtype=np.float64)
        f0, t = pw.dio(x, RATE, f0_floor=100, f0_ceil=650, frame_period=FRAME)
        f0 = pw.stonemask(x, f0, t, RATE)
        sp = pw.cheaptrick(x, f0, t, RATE)
        ap = pw.d4c(x, f0, t, RATE)
        voiced = np.flatnonzero(f0 > 100)
        for k in voiced:
            lo, hi = max(0, k-4), min(len(f0), k+5)
            if np.count_nonzero(f0[lo:hi]) < hi-lo:
                continue
            # Prefer a strong, steady vowel with low noise.
            strength = float(np.sum(sp[k]))
            stability = float(np.std(f0[lo:hi]) / max(1, np.mean(f0[lo:hi])))
            noise = float(np.mean(ap[k,:80]))
            score = np.log(strength+1e-12) - 7*stability - 2*noise
            candidates.append((score, sp[lo:hi].copy(), ap[lo:hi].copy()))
    if not candidates:
        raise RuntimeError("No stable voiced Xenia vowel found")
    candidates.sort(key=lambda c:c[0], reverse=True)
    spec = np.median(candidates[0][1], axis=0)
    aper = np.median(candidates[0][2], axis=0)
    # Continuous F0 curve, no silence between neighboring notes within a phrase.
    times = np.arange(int(DURATION * 1000 / FRAME)+1) * FRAME / 1000
    fcurve = np.zeros(len(times))
    volume = np.zeros(len(times))
    last = hz(bars[0][0][0])
    clock = 0.0
    for bar_index, bar in enumerate(bars):
        for note_index,(note,dur) in enumerate(bar):
            end = clock + dur*beat
            idx = np.flatnonzero((times >= clock) & (times < end))
            t = times[idx]-clock
            target = hz(note)
            glide = np.clip(t/.065,0,1)
            glide = glide*glide*(3-2*glide)
            fcurve[idx] = (last+(target-last)*glide)*(1+.007*np.sin(2*np.pi*5.2*t))
            # Small syllable emphasis without cutting the voice to silence.
            volume[idx] = .85 + .15*np.sin(np.pi*np.clip(t/(dur*beat),0,1))
            if note_index == 0 and bar_index % 2 == 0:
                volume[idx] *= np.clip(t/.085,0,1)
            if note_index == len(bar)-1 and bar_index % 2 == 1:
                volume[idx] *= np.clip((end-times[idx])/.10,0,1)
            last = target
            clock=end
    spectra = np.tile(spec,(len(times),1))
    noise = np.tile(np.clip(aper,.002,.82),(len(times),1))
    voice = pw.synthesize(np.ascontiguousarray(fcurve),np.ascontiguousarray(spectra),np.ascontiguousarray(noise),RATE,FRAME)
    voice = voice[:N]
    voice = voice*np.interp(np.arange(len(voice))/RATE,times,volume)
    voice = normalize(np.pad(voice,(0,max(0,N-len(voice))))[:N]) * .38

    # A gentle orchestral-style backing: warm brass, strings, bass and timpani.
    music = np.zeros(N)
    for i, chord in enumerate(chords):
        start = i*4*beat
        for j,note in enumerate(chord[1:]):
            length = min(N,round(RATE*2.08))
            t=np.arange(length)/RATE
            f=hz(note)
            pad = (np.sin(2*np.pi*f*t)+.18*np.sin(4*np.pi*f*t)+.07*np.sin(6*np.pi*f*t)+.18*np.sin(2*np.pi*f*1.003*t))
            mix_at(music,pad*envelope(length,.15,.25),start,.037)
        for k in (0,2):
            length=round(RATE*.88)
            t=np.arange(length)/RATE
            f=hz(chord[0] if k==0 else chord[0]+7)
            bass=(np.sin(2*np.pi*f*t)+.2*np.sin(4*np.pi*f*t))*envelope(length,.04,.16)
            mix_at(music,bass,start+k*beat,.075)
            length=round(RATE*.3)
            t=np.arange(length)/RATE
            drum=(np.sin(2*np.pi*(65*t+18*(1-np.exp(-12*t))/12))+.12*rng.normal(size=length))*np.exp(-15*t)*envelope(length,.012,.06)
            mix_at(music,drum,start+k*beat,.09)
        # Sparse answering horn notes, softer than the singing.
        for k,note in ((1,chord[2]),(3,chord[3])):
            length=round(RATE*.34)
            t=np.arange(length)/RATE
            f=hz(note)
            horn=(np.sin(2*np.pi*f*t)+.28*np.sin(4*np.pi*f*t)+.09*np.sin(6*np.pi*f*t))*envelope(length,.055,.10)
            mix_at(music,horn,start+k*beat,.045)
    mixed = voice + music
    for delay,gain in ((.09,.075),(.17,.045)):
        n=round(delay*RATE)
        mixed[n:]+=voice[:-n]*gain
    mixed *= envelope(N,.09,.45)
    mixed = normalize(mixed)*.88
    wav=work/"credits.wav"
    sf.write(wav,mixed,RATE)
    target=pathlib.Path("assets/audio/pulsik-credits-v2.mp3")
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","loudnorm=I=-16:TP=-1.5:LRA=7","-ar",str(RATE),"-ac","1","-c:a","libmp3lame","-b:a","128k",str(target)],check=True)
    assert target.stat().st_size>100000
    print("Generated",target,DURATION,"seconds")
