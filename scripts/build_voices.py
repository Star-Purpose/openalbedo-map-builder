"""Speak the Ask-a-local lines ahead of time, with open models and native speakers' voices.

Reads a job file (one JSON line per clip: lang, key, line) from the voices dataset, speaks every
line that has no clip yet, and publishes clips/{lang}/{key}.mp3 there. The OpenAlbedo map plays
these clips; a line with no clip falls back to the phone's own voice.

Engines (all free and open):
  indic       AI4Bharat IndicF5 (MIT), for Indian languages. It copies the voice of a short reference
              recording; ours are native speakers from AI4Bharat Rasa (CC BY 4.0), kept in refs/.
              Place names written in Latin letters are first written in the language's own script
              with AI4Bharat IndicXlit (MIT), as a local would say them.
  chatterbox  Resemble AI Chatterbox Multilingual (MIT), for English and 22 other languages.

    python scripts/build_voices.py --jobs jobs/odisha.jsonl --engine indic --shard 0 --shards 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = os.environ.get("VOICE_REPO", "StarPurpose/openalbedo-voices")
TOKEN = os.environ.get("HF_TOKEN") or None
INDIC = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
CHATTERBOX = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
              "pl", "pt", "ru", "sv", "sw", "tr", "zh"}
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'&.\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9'&.\-]*)*")


def engine_langs(engine: str) -> set:
    return INDIC if engine == "indic" else CHATTERBOX - INDIC


class Indic:
    def __init__(self):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True, token=TOKEN)
        self.xlit = {}
        self.refs = {}

    def _ref(self, lang):
        if lang not in self.refs:
            wav = hf_hub_download(REPO, f"refs/{lang}.wav", repo_type="dataset", token=TOKEN)
            txt = Path(hf_hub_download(REPO, f"refs/{lang}.txt", repo_type="dataset", token=TOKEN)).read_text("utf-8")
            self.refs[lang] = (wav, txt.strip())
        return self.refs[lang]

    def native(self, text, lang):
        """'ଶୁଣନ୍ତୁ, Lingaraj Temple କେମିତି ଯିବି?' -> the name in Odia letters too."""
        if not LATIN.search(text):
            return text
        if lang not in self.xlit:
            from ai4bharat.transliteration import XlitEngine
            self.xlit[lang] = XlitEngine(lang, beam_width=4, rescore=False, src_script_type="en")
        eng = self.xlit[lang]

        def one(m):
            out = eng.translit_sentence(m.group(0).replace("-", " "), lang_code=lang)
            return out if isinstance(out, str) else out.get(lang, m.group(0))
        return LATIN.sub(one, text)

    def speak(self, text, lang):
        import numpy as np
        wav, ref_text = self._ref(lang)
        a = self.model(self.native(text, lang), ref_audio_path=wav, ref_text=ref_text)
        if a.dtype == np.int16:
            a = a.astype(np.float32) / 32768.0
        return np.asarray(a, dtype=np.float32), 24000


class Chatterbox:
    def __init__(self):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

    def speak(self, text, lang):
        wav = self.model.generate(text, language_id=lang)
        return wav.squeeze(0).cpu().numpy(), self.model.sr


def to_mp3(audio, sr, path: Path):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        sf.write(t.name, audio, sr)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", t.name, "-ac", "1", "-ar", "24000",
                    "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                           "silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                    "-b:a", "48k", str(path)], check=True)
    os.unlink(t.name)


def publish(api: HfApi, folder: Path, message: str):
    for attempt in range(5):
        try:
            api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(folder), path_in_repo="clips",
                              commit_message=message, token=TOKEN)
            return
        except Exception as e:  # other shards commit at the same time
            print("upload retry", attempt + 1, e, flush=True)
            time.sleep(20 * (attempt + 1))
    raise SystemExit("upload failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="Path of the job file in the voices dataset")
    ap.add_argument("--engine", choices=("indic", "chatterbox"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=320, help="Stop and publish before the runner's time limit")
    ap.add_argument("--batch", type=int, default=40, help="Publish every this many clips")
    args = ap.parse_args()

    api = HfApi(token=TOKEN)
    have = {f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith("clips/")}
    jobs_path = hf_hub_download(REPO, args.jobs, repo_type="dataset", token=TOKEN)
    langs = engine_langs(args.engine)
    todo = []
    for i, line in enumerate(Path(jobs_path).read_text("utf-8").splitlines()):
        j = json.loads(line)
        if i % args.shards == args.shard and j["lang"] in langs and f"clips/{j['lang']}/{j['key']}.mp3" not in have:
            todo.append(j)
    print(f"{args.engine} shard {args.shard}/{args.shards}: {len(todo)} clips to make", flush=True)
    if not todo:
        return
    eng = Indic() if args.engine == "indic" else Chatterbox()
    start, out, done, failed = time.time(), Path(tempfile.mkdtemp()) / "clips", 0, 0
    pending = 0
    for j in todo:
        if time.time() - start > args.minutes * 60:
            print("time limit reached; the next run continues", flush=True)
            break
        t = time.time()
        try:
            audio, sr = eng.speak(j["line"], j["lang"])
            to_mp3(audio, sr, out / j["lang"] / f"{j['key']}.mp3")
            done += 1
            pending += 1
            print(f"{j['lang']} {j['key']} {time.time() - t:.0f}s  {j['line']}", flush=True)
        except Exception as e:
            failed += 1
            print(f"FAILED {j['lang']} {j['key']}: {e}", flush=True)
        if pending >= args.batch:
            publish(api, out, f"Voices: {pending} clips ({args.engine} shard {args.shard})")
            for f in out.rglob("*.mp3"):
                f.unlink()
            pending = 0
    if pending:
        publish(api, out, f"Voices: {pending} clips ({args.engine} shard {args.shard})")
    print(f"made {done}, failed {failed}", flush=True)
    if failed and not done:
        sys.exit(1)


if __name__ == "__main__":
    main()
