import pathlib, re, subprocess, tempfile
import torch
import soundfile as sf
import numpy as np

root = pathlib.Path("assets/audio")
model_path = pathlib.Path(tempfile.gettempdir()) / "v5_6_ru.pt"
torch.set_num_threads(4)
torch.hub.download_url_to_file("https://models.silero.ai/models/tts/ru/v5_6_ru.pt", str(model_path))
model = torch.package.PackageImporter(str(model_path)).load_pickle("tts_models", "model")
model.to(torch.device("cpu"))
rate = 48000
tracks = re.split(r"^## ", (root / "README.md").read_text(encoding="utf-8"), flags=re.M)[1:]
assert len(tracks) == 9
for track in tracks:
    name, text = track.split("\n", 1)
    assert re.fullmatch(r"[a-z]+\.mp3", name.strip())
    text = text.strip().replace("карта клиентского пути (карта клиентского пути, си джей эм)", "карта клиентского пути").replace("Junior", "Джуниор").replace("2027 года", "две тысячи двадцать седьмого года").replace("25 недель", "двадцать пять недель")
    audio = []
    for para in text.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+", para.strip())
        for sentence in sentences:
            if not sentence.strip(): continue
            with torch.inference_mode():
                wave = model.apply_tts(text=sentence, speaker="eugene", sample_rate=rate, put_accent=True, put_yo=True)
            audio.append(wave.detach().cpu().numpy().reshape(-1))
            audio.append(np.zeros(int(rate*0.16), dtype=np.float32))
        audio.append(np.zeros(int(rate*0.35), dtype=np.float32))
    with tempfile.TemporaryDirectory() as tmp:
        wav = pathlib.Path(tmp) / "speech.wav"
        sf.write(wav, np.concatenate(audio), rate)
        target = root / name.strip()
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(wav),"-af","atempo=0.96,highpass=f=65,loudnorm=I=-17:TP=-1.5:LRA=7","-ar","48000","-ac","1","-c:a","libmp3lame","-b:a","96k",str(target)], check=True)
        assert target.stat().st_size > 10000
        print(target, target.stat().st_size, flush=True)
