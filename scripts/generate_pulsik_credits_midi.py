"""Render user-supplied licensed MIDI and a Xenia lead vocal in unison."""
import pathlib
import base64
import gzip
import pretty_midi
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

with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    midi_path = work / "source.mid"
    midi_path.write_bytes(gzip.decompress(base64.b64decode(pathlib.Path("scripts/pulsik_credits_midi.gz.b64").read_text().strip())))
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    lead = next(t for t in midi.instruments if t.name == "Pulsik lead")
    melody = sorted(lead.notes, key=lambda n: (n.start, -n.pitch))
    assert len(melody) > 10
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
    last = hz(melody[0].pitch)
    previous_end = -1
    for note in melody:
        start, end = float(note.start), float(note.end)
        idx = np.flatnonzero((times >= start) & (times < end))
        if not len(idx):
            continue
        t = times[idx] - start
        duration = end - start
        # Sing in the natural childlike upper register with short, gentle articulation.
        pitch = note.pitch
        while pitch < 62:
            pitch += 12
        while pitch > 79:
            pitch -= 12
        target = hz(pitch)
        initial = last if start-previous_end < .045 else target
        glide = np.clip(t/.035,0,1)
        glide = glide*glide*(3-2*glide)
        vibrato = .005*np.clip((t-.10)/.12,0,1)*np.sin(2*np.pi*5.4*t)
        fcurve[idx] = (initial+(target-initial)*glide)*(1+vibrato)
        attack = min(.045,duration*.20)
        release = min(.075,duration*.25)
        volume[idx] = (.72+.24*note.velocity/127)*np.minimum(np.clip(t/max(.005,attack),0,1),np.clip((end-times[idx])/max(.005,release),0,1))
        last = target
        previous_end = end
    spectra = np.tile(spec,(len(times),1))
    noise = np.tile(np.clip(aper,.002,.82),(len(times),1))
    voice = pw.synthesize(np.ascontiguousarray(fcurve),np.ascontiguousarray(spectra),np.ascontiguousarray(noise),RATE,FRAME)
    voice = voice[:N]
    voice = voice*np.interp(np.arange(len(voice))/RATE,times,volume)
    voice = np.pad(voice,(0,max(0,N-len(voice))))[:N]
    active = np.interp(np.arange(N)/RATE,times,volume) > .35
    assert np.count_nonzero(active) > RATE*3, "Too little vocal activity"
    assert np.all(np.isfinite(voice)), "Invalid vocal samples"
    raw_rms = float(np.sqrt(np.mean(voice[active]**2)))
    assert raw_rms > 1e-8, "Synthesized vocal is silent"
    voice = normalize(voice) * .78
    vocal_rms = float(np.sqrt(np.mean(voice[active]**2)))
    print("Vocal active seconds:",np.count_nonzero(active)/RATE,"raw RMS:",raw_rms,"normalized RMS:",vocal_rms,flush=True)

    # Render the supplied multitrack MIDI with a General MIDI orchestral soundfont.
    backing = work / "backing.wav"
    soundfont = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    # Remove the dedicated guide melody from the instrumental mix.
    # The vocal now takes the lead rather than doubling a loud MIDI instrument.
    midi.instruments = [instrument for instrument in midi.instruments if instrument is not lead]
    backing_midi = work / "backing.mid"
    midi.write(str(backing_midi))
    subprocess.run(["fluidsynth","-ni","-g","0.8","-r",str(RATE),"-F",str(backing),soundfont,str(backing_midi)],check=True)
    orchestral, sr = sf.read(backing,dtype="float64",always_2d=True)
    assert sr == RATE
    music = normalize(np.pad(orchestral.mean(axis=1),(0,max(0,N-len(orchestral))))[:N])
    music_rms = float(np.sqrt(np.mean(music[active]**2)))
    # Set accompaniment 16 dB below the vocal on active sung phrases.
    gain = min(.16, vocal_rms * 10**(-16/20) / max(music_rms,1e-8))
    music *= gain
    actual_rms = float(np.sqrt(np.mean(music[active]**2)))
    print("Voice-to-backing RMS difference (dB):",20*np.log10(vocal_rms/max(actual_rms,1e-8)),flush=True)
    mixed = voice + music
    for delay,gain in ((.09,.035),(.17,.015)):
        n=round(delay*RATE)
        mixed[n:]+=voice[:-n]*gain
    mixed *= envelope(N,.09,.45)
    mixed = normalize(mixed)*.88
    wav=work/"credits.wav"
    sf.write(wav,mixed,RATE)
    target=pathlib.Path("assets/audio/pulsik-credits-midi-v2.mp3")
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","loudnorm=I=-16:TP=-1.5:LRA=7","-ar",str(RATE),"-ac","1","-c:a","libmp3lame","-b:a","128k",str(target)],check=True)
    assert target.stat().st_size>100000
    print("Generated",target,DURATION,"seconds")
