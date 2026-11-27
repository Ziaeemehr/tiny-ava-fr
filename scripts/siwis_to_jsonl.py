"""Convert the SIWIS French Speech Synthesis Database to tiny_voca.prepare JSONL.

Uses parts 1-3 (the main speaker, segmented). Part 4 is unsegmented and part 5
is another speaker. Audio is resampled from 44.1 kHz to 24 kHz. The split is a
fixed hash of the utterance id: about 2% validation, 2% test, the rest train.

    python scripts/siwis_to_jsonl.py --siwis data/siwis_raw/SiwisFrenchSpeechSynthesisDatabase --output data/siwis
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import soundfile as sf

RATE = 24000
PARTS = ("part1", "part2", "part3")
SOURCE_URL = "https://datashare.ed.ac.uk/handle/10283/2353"


def split_of(identifier):
    bucket = int(hashlib.sha256(identifier.encode()).hexdigest(), 16) % 100
    return "validation" if bucket < 2 else "test" if bucket < 4 else "train"


def convert(job):
    source, target = job
    if not target.exists():  # resumable: finished files are kept
        wave, _ = librosa.load(source, sr=RATE, mono=True, res_type="soxr_hq")
        temporary = target.with_suffix(".tmp.wav")
        sf.write(temporary, wave, RATE, subtype="PCM_16")
        temporary.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--siwis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", default="F2", help="speaker label; must be in Config.speakers")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (args.output/"wavs").mkdir(parents=True, exist_ok=True)
    rows, jobs = {"train": [], "validation": [], "test": []}, []
    for part in PARTS:
        for wav in sorted((args.siwis/"wavs"/part).glob("*.wav")):
            text_file = args.siwis/"text"/part/(wav.stem+".txt")
            if not text_file.is_file():
                print("no text, skipped:", wav)
                continue
            text = " ".join(text_file.read_text(encoding="utf-8").split())
            if not text:
                print("empty text, skipped:", wav)
                continue
            identifier = f"siwis-{part}-{wav.stem}"  # no "/": evaluate uses the id as a file name
            split = split_of(identifier)
            target = args.output/"wavs"/(wav.stem+".wav")
            jobs.append((wav, target))
            rows[split].append({"id": identifier, "text": text, "voice_id": args.voice, "audio": f"wavs/{target.name}",
                                "split": split, "origin": "SIWIS French Speech Synthesis Database",
                                "source_id": f"{part}/{wav.name}", "source_license": "CC-BY-4.0", "source_url": SOURCE_URL})
    names = [t.name for _, t in jobs]
    assert len(names) == len(set(names)), "file names collide across parts"
    with ProcessPoolExecutor(args.workers) as pool:
        for count, _ in enumerate(pool.map(convert, jobs, chunksize=32), 1):
            if count % 1000 == 0:
                print(f"{count}/{len(jobs)} resampled", flush=True)
    for split, items in rows.items():
        with (args.output/f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in items:
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    print(json.dumps({split: len(items) for split, items in rows.items()}))


if __name__ == "__main__":
    main()
