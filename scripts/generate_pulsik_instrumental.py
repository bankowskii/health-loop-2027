"""Render the existing credits accompaniment unchanged, without any vocals."""
import pathlib, tempfile, subprocess
import numpy as np
import soundfile as sf
import pretty_midi as pm
RATE=48000
N=int(RATE*24.5)
chords=[(48,55,60,64),(48,55,60,64),(53,60,65,69),(43,55,59,62),
        (45,57,60,64),(48,55,60,64),(53,60,65,69),(43,55,59,62),
        (48,55,60,64),(45,57,60,64),(53,60,65,69),(48,55,60,64)]
out=pathlib.Path("assets/audio")
out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    work=pathlib.Path(tmp)
    midi=pm.PrettyMIDI(initial_tempo=120)
    piano=pm.Instrument(8,name="Celesta")
    strings=pm.Instrument(48,name="Soft strings")
    bass=pm.Instrument(43,name="Contrabass")
    for i,c in enumerate(chords):
        start=i*2
        for j in (0,1,2,3):
            piano.notes.append(pm.Note(48,c[1+j%3]+12,start+j*.5,start+j*.5+.27))
        for pitch in c[1:]:
            strings.notes.append(pm.Note(35,pitch,start,start+1.93))
        for j in (0,1):
            bass.notes.append(pm.Note(45,c[0],start+j,start+j+.70))
    midi.instruments.extend([piano,strings,bass])
    midi_path=work/"backing.mid"
    midi.write(str(midi_path))
    backing=work/"backing.wav"
    subprocess.run(["fluidsynth","-ni","-g","0.7","-r",str(RATE),"-F",str(backing),
                    "/usr/share/sounds/sf2/FluidR3_GM.sf2",str(midi_path)],check=True)
    music,sr=sf.read(backing,dtype="float64",always_2d=True)
    assert sr==RATE
    music=np.pad(music.mean(axis=1),(0,max(0,N-len(music))))[:N]
    assert np.isfinite(music).all() and np.max(np.abs(music))>.00001
    wav=work/"instrumental.wav"
    sf.write(wav,music,RATE)
    target=out/"pulsik-credits-instrumental.mp3"
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(wav),"-af","afade=t=in:st=0:d=0.025,afade=t=out:st=24.1:d=0.4,loudnorm=I=-19:TP=-2:LRA=7","-ar",str(RATE),"-ac","1","-c:a","libmp3lame","-b:a","128k",str(target)],check=True)
    assert target.stat().st_size>100000
    print("Instrumental only:",target,flush=True)
