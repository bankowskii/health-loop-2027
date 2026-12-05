import json, pathlib, re, subprocess, tempfile
import torch, numpy as np, soundfile as sf
root=pathlib.Path("assets/audio/pulsik")
root.mkdir(parents=True,exist_ok=True)
groups=json.loads(pathlib.Path("assets/editorial/pulsik-tour-data.js").read_text(encoding="utf-8").split("=",1)[1].strip().rstrip(";"))
html=pathlib.Path("index.html").read_text(encoding="utf-8")
annotations=json.loads(re.search(r"annotations=(\{.*?\}),welcome=",html).group(1))
tracks={"tour-"+r[0]:r[2] for g in groups for r in g[1]}
tracks.update({"short-"+k:v for k,v in annotations.items()})
assert len(tracks)==57
torch.set_num_threads(4)
p=pathlib.Path(tempfile.gettempdir())/"v5_6_ru.pt"
torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_6_ru.pt",str(p))
model=torch.package.PackageImporter(str(p)).load_pickle("tts_models","model")
model.to(torch.device("cpu"))
rate=48000
for name,text in tracks.items():
    text=text.replace("HEALTH MEDIA","Хэлс Медиа").replace("HEALTH SHOP","Хэлс Шоп").replace("HEALTH TRUST","Хэлс Траст").replace("HEALTH CLUB","Хэлс Клаб").replace("HEALTH LAUNCH","Хэлс Лонч").replace("HEALTH LOOP","Хэлс Луп").replace("25 недель","двадцать пять недель")
    audio=[]
    for sentence in re.split(r"(?<=[.!?…])\s+",text):
        if not sentence.strip(): continue
        with torch.inference_mode():
            wave=model.apply_tts(text=sentence,speaker="xenia",sample_rate=rate,put_accent=True,put_yo=True)
        audio.extend([wave.detach().cpu().numpy().reshape(-1),np.zeros(int(rate*.14),dtype=np.float32)])
    with tempfile.TemporaryDirectory() as tmp:
        wav=pathlib.Path(tmp)/"voice.wav"
        sf.write(wav,np.concatenate(audio),rate)
        target=root/(name+".mp3")
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(wav),"-af","asetrate=62400,aresample=48000,atempo=0.82,highpass=f=90,loudnorm=I=-17:TP=-1.5:LRA=7","-ar","48000","-ac","1","-c:a","libmp3lame","-b:a","64k",str(target)],check=True)
        assert target.stat().st_size>5000
        print(target,flush=True)
(root/"README.md").write_text("Pulsik voice: Silero TTS v5.6 Russian, xenia, pitch shifted +4.5 semitones. Synthetic character voice, not an actual child recording. Silero model license CC BY-NC 4.0: https://github.com/snakers4/silero-models .\n",encoding="utf-8")
