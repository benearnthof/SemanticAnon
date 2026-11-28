import json
from pathlib import Path
import os

ROOT = Path("/workspace")
AUDIO = ROOT / "data" / "audio"
DIARIZED = ROOT / "data" / "diarized" 
TRANSCRIPTS = ROOT / "data" / "transcripts"

audiodata = os.listdir(AUDIO)
meta = audiodata[-1]
mp3 = audiodata[-2]

print(meta)
print(mp3)

with open(AUDIO/meta, encoding = "utf-8") as f:
    metadata = json.load(f)

print(metadata.keys())

diarized = os.listdir(DIARIZED)
diar = diarized[-1]

with open(DIARIZED/diar) as f:
    diar = json.load(f)

print(diar.keys())
print(diar["audio"])
print(diar["transcript"])
print(diar["segments"][0:4])
print(diar["diarization"][0:4])
print(len(diar["speaker_embeddings"]))
print(len(diar["speaker_embeddings"]["SPEAKER_01"]))
print(diar["speaker_embeddings"]["SPEAKER_01"][0:4])

trans = os.listdir(TRANSCRIPTS)
print(trans[0])
with open(TRANSCRIPTS/trans[0]) as f:
    out = f.readlines()

print(out)
