"""Original playful credits melody: articulated Xenia 'lya' syllables over MIDI."""
import pathlib, tempfile, subprocess
import numpy as np
import soundfile as sf
import torch
import pyworld as pw
import pretty_midi as pm

RATE=48000
FRAME=5.0
DURATION=24.5
N=int(RATE*DURATION)
torch.set_num_threads(4)

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x)**2)))

def fade(x, attack=.006, release=.025):
    x=x.copy()
    a=min(len(x)//2,max(1,int(attack*RATE)))
    r=min(len(x)//2,max(1,int(release*RATE)))
    x[:a]*=np.linspace(0,1,a)
    x[-r:]*=np.linspace(1,0,r)
    return x

def encode(x,path):
    sf.write(path.with_suffix(".wav"),x,RATE)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(path.with_suffix(".wav")),"-c:a","libmp3lame","-b:a","128k",str(path)],check=True)
    path.with_suffix(".wav").unlink()

# A new, lighthearted little adventure tune. Each note is an articulated "ля".
# 12 bars of 4 beats, 120 BPM. Rests let the character breathe.
bars=[
 [(67,.5),(69,.5),(71,.5),(69,.5),(67,1),(None,1)],
 [(64,.5),(67,.5),(69,1),(67,.75),(64,.75),(None,.5)],
 [(65,.5),(67,.5),(69,.5),(72,.5),(71,1),(None,1)],
 [(69,.5),(67,.5),(65,1),(67,1.5),(None,.5)],
 [(72,.5),(71,.5),(69,.5),(67,.5),(69,1),(None,1)],
 [(64,.5),(67,.5),(71,1),(69,.75),(67,.75),(None,.5)],
 [(65,.5),(69,.5),(72,.5),(74,.5),(72,1),(None,1)],
 [(71,.5),(69,.5),(67,1),(65,1.5),(None,.5)],
 [(67,.5),(69,.5),(71,.5),(74,.5),(72,1),(None,1)],
 [(69,.5),(72,.5),(74,1),(76,.75),(74,.75),(None,.5)],
 [(72,.5),(69,.5),(67,.5),(65,.5),(67,1),(None,1)],
 [(64,.5),(67,.5),(69,.5),(67,.5),(72,1.5),(None,.5)]
]
chords=[(48,55,60,64),(48,55,60,64),(53,60,65,69),(43,55,59,62),
        (45,57,60,64),(48,55,60,64),(53,60,65,69),(43,55,59,62),
        (48,55,60,64),(45,57,60,64),(53,60,65,69),(48,55,60,64)]
out=pathlib.Path("assets/audio")
out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    work=pathlib.Path(tmp)
    p=work/"v5_6_ru.pt"
    torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_6_ru.pt",str(p))
    model=torch.package.PackageImporter(str(p)).load_pickle("tts_models","model")
    model.to(torch.device("cpu"))

    # Keep the actual time-varying consonant and vowel from Xenia recordings.
    # No static formant template or continuous drone.
    samples=[]
    for phrase in ("Ля!","Ля-а!","Ля-а-а.","Ля."):
        with torch.inference_mode():
            audio=model.apply_tts(text=phrase,speaker="xenia",sample_rate=RATE,put_accent=True,put_yo=True)
        x=np.ascontiguousarray(audio.detach().cpu().numpy().reshape(-1),dtype=np.float64)
        hit=np.flatnonzero(np.abs(x)>max(0.001,np.max(np.abs(x))*.018))
        if not len(hit): continue
        x=np.ascontiguousarray(x[max(0,hit[0]-480):min(len(x),hit[-1]+720)])
        f0,t=pw.dio(x,RATE,f0_floor=95,f0_ceil=700,frame_period=FRAME)
        f0=pw.stonemask(x,f0,t,RATE)
        sp=pw.cheaptrick(x,f0,t,RATE)
        ap=pw.d4c(x,f0,t,RATE)
        voiced=np.flatnonzero(f0>0)
        if len(voiced)<9: continue
        samples.append((f0,t,sp,ap,voiced))
    assert samples,"No usable Xenia syllables"

    def syllable(note,duration,variant):
        f0,t,sp,ap,voiced=samples[variant%len(samples)]
        duration=max(.12,duration)
        # Preserve the onset and release, stretch only the vowel body.
        a=float(t[voiced[0]])
        b=float(t[voiced[-1]])
        source_end=float(t[-1])
        new_t=np.arange(0,duration,FRAME/1000)
        head=min(.07,max(.025,a+.025),duration*.26)
        tail=min(.055,max(.025,source_end-b+.012),duration*.23)
        source_t=np.interp(new_t,[0,head,duration-tail,duration],
                           [0,min(b,a+.025),max(a+.025,b-.02),source_end])
        pos=np.clip(source_t/(FRAME/1000),0,len(t)-1)
        low=np.floor(pos).astype(int)
        high=np.minimum(low+1,len(t)-1)
        w=(pos-low)[:,None]
        spec=(1-w)*sp[low]+w*sp[high]
        noise=(1-w)*ap[low]+w*ap[high]
        nearest=np.rint(pos).astype(int)
        original=f0[nearest]
        median=float(np.median(f0[voiced]))
        target=440*2**((note-69)/12)
        # Retain gentle natural pitch movement, but align to the melody.
        contour=np.clip(original/max(median,1),.85,1.15)
        tuned=target*(1+.18*(contour-1))
        tuned*=1+.004*np.sin(2*np.pi*5.2*new_t)
        tuned[original<=0]=0
        y=pw.synthesize(np.ascontiguousarray(tuned),np.ascontiguousarray(spec),np.ascontiguousarray(noise),RATE,FRAME)
        count=round(duration*RATE)
        y=np.pad(y,(0,max(0,count-len(y))))[:count]
        y=fade(y)
        return y/max(rms(y),1e-8)*.10

    voice=np.zeros(N)
    clock=.12
    k=0
    for bar in bars:
        for note,beats in bar:
            length=beats*.5
            if note is not None:
                sung=syllable(note,max(.12,length-.025),k)
                start=round(clock*RATE)
                stop=min(N,start+len(sung))
                voice[start:stop]+=sung[:stop-start]*(.92+.08*np.cos(k*1.7))
                k+=1
            clock+=length
    assert np.isfinite(voice).all() and rms(voice)>.015
    peak=max(abs(voice))
    if peak>.82: voice*=.82/peak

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
    # Keep the actual syllables clearly in front; no reverb on the lead.
    active=np.abs(voice)>.025
    assert active.sum()>RATE
    music*=rms(voice[active])*10**(-13/20)/max(rms(music[active]),1e-8)
    mixed=fade(voice+music,.025,.40)
    gain=min(.9/max(np.max(np.abs(mixed)),1e-8),1.8)
    encode(mixed*gain,out/"pulsik-credits-lala.mp3")
    encode(voice*gain,out/"pulsik-credits-lala-vocal.mp3")
    print("Syllables:",k,"Vocal RMS:",rms(voice),"Backing RMS:",rms(music),flush=True)
