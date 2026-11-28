"""Rebuild CSS10 French from the full-band LibriVox originals, as prepare JSONL.

CSS10 French (one male reader, Gilles G. Le Blanc) was cut from the 64 kbps
LibriVox MP3s, which are low-passed near 10 kHz. The VBR MP3s of the same
recordings keep more of the 10-12 kHz band (5-8 dB more energy there). For each CSS10 clip this script finds its
position in the 64 kbps chapter audio (same encode, so the correlation is
near exact), maps it onto the VBR file of the same chapter and cuts the clip
there at 24 kHz. CSS10's spoken-form text (normalized_text) is kept.

LibriVox recordings and the book texts are in the public domain.

    python scripts/css10_librivox_to_jsonl.py --css10 data/css10_fr_raw/French \
        --librivox data/librivox --output data/css10fr
"""
import argparse
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import fftconvolve

RATE = 24000
MATCH_RATE = 8000
MIN_SCORE = 0.8          # normalized correlation needed to accept a clip
SEARCH_SECONDS = 120     # how far past the previous clip to look
BOOKS = {  # CSS10 id prefix: (archive.org item, chapter file stem)
    "lesmis": ("lesmiserables_t5_glb_librivox", "lesmiserables_t5_{:02d}_hugo"),
    "lupincontresholme": ("lupincontresholmes_1311_librivox", "lupincontresholmes_{:02d}_leblanc"),
}
SOURCE_URL = "https://archive.org/details/{}"


def split_of(identifier):
    bucket = int(hashlib.sha256(identifier.encode()).hexdigest(), 16) % 100
    return "validation" if bucket < 2 else "test" if bucket < 4 else "train"


def best_match(clip, window):
    """Lag and normalized correlation of ``clip`` inside ``window``."""
    if len(window) < len(clip):
        return 0, 0.0
    dot = fftconvolve(window, clip[::-1], mode="valid")
    energy = np.concatenate(([0.0], np.cumsum(window.astype(np.float64) ** 2)))
    norms = np.sqrt(energy[len(clip):] - energy[:-len(clip)]) * np.linalg.norm(clip) + 1e-9
    score = dot / norms
    lag = int(np.argmax(score))
    return lag, float(score[lag])


def chapters(librivox, item, stem):
    out, number = [], 1
    while (librivox/item/(stem.format(number)+"_64kb.mp3")).is_file():
        out.append((librivox/item/(stem.format(number)+"_64kb.mp3"), librivox/item/(stem.format(number)+".mp3")))
        number += 1
    if not out:
        raise FileNotFoundError(f"no chapters for {item} in {librivox}")
    return out


def process_book(job):
    prefix, clips, librivox, output = job
    item, stem = BOOKS[prefix]
    parts = chapters(librivox, item, stem)
    book, starts = [], [0]
    for low, _ in parts:
        wave, _ = librosa.load(low, sr=MATCH_RATE, mono=True, res_type="soxr_hq")
        book.append(wave)
        starts.append(starts[-1]+len(wave))
    book = np.concatenate(book)
    starts = np.array(starts)
    placed, cursor = [], 0
    for identifier, text, audio in clips:
        clip, sr = sf.read(io.BytesIO(audio), dtype="float32")
        clip = librosa.resample(clip, orig_sr=sr, target_sr=MATCH_RATE, res_type="soxr_hq")
        end = min(len(book), cursor+len(clip)+SEARCH_SECONDS*MATCH_RATE)
        lag, score = best_match(clip, book[cursor:end])
        position = cursor+lag
        if score < MIN_SCORE:  # out of order or a gap: search the whole book once
            position, score = best_match(clip, book)
        if score < MIN_SCORE:
            placed.append((identifier, text, None, None, score))
            continue
        cursor = position+len(clip)
        chapter = int(np.searchsorted(starts, position, side="right"))-1
        placed.append((identifier, text, chapter, ((position-starts[chapter])/MATCH_RATE, len(clip)/MATCH_RATE), score))
    rows, rejected = [], []
    by_chapter = {}
    for entry in placed:
        if entry[2] is None:
            rejected.append({"id": entry[0], "score": round(entry[4], 3)})
        else:
            by_chapter.setdefault(entry[2], []).append(entry)
    for chapter, entries in sorted(by_chapter.items()):
        low, high = parts[chapter]
        reference, _ = librosa.load(low, sr=MATCH_RATE, mono=True, res_type="soxr_hq", duration=60)
        full = librosa.load(high, sr=RATE, mono=True, res_type="soxr_hq")[0]
        probe = librosa.resample(full[:60*RATE], orig_sr=RATE, target_sr=MATCH_RATE, res_type="soxr_hq")
        # Encoder delay differs between the two MP3s: align their first minute (lag within +-2 s).
        shift, _ = best_match(reference[2*MATCH_RATE:-2*MATCH_RATE], probe)
        shift = (shift-2*MATCH_RATE)/MATCH_RATE  # seconds the VBR file is late
        for identifier, text, _, (start, duration), score in entries:
            begin = int(round((start+shift)*RATE))
            piece = full[max(begin, 0):begin+int(round(duration*RATE))]
            name = identifier+".wav"
            sf.write(output/"wavs"/name, piece, RATE, subtype="PCM_16")
            rows.append({"id": "css10-"+identifier, "text": text, "audio": f"wavs/{name}", "match_score": round(score, 3),
                         "source_id": f"{item}/{high.name}@{start+shift:.3f}+{duration:.3f}"})
    return prefix, rows, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--css10", type=Path, required=True, help="Directory with the CSS10 French parquet files")
    parser.add_argument("--librivox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", default="M2")
    parser.add_argument("--limit", type=int, help="First N clips per book (test run)")
    args = parser.parse_args()
    (args.output/"wavs").mkdir(parents=True, exist_ok=True)
    clips = {prefix: [] for prefix in BOOKS}
    for path in sorted(args.css10.glob("*.parquet")):
        for row in pq.read_table(path, columns=["audio", "normalized_text"]).to_pylist():
            identifier = Path(row["audio"]["path"]).stem
            prefix = identifier.split("_")[0]
            if prefix not in clips:
                raise ValueError(f"unknown CSS10 book prefix in {identifier!r}")
            text = " ".join((row["normalized_text"] or "").split())
            if text:
                clips[prefix].append((identifier, text, row["audio"]["bytes"]))
    for prefix in clips:
        clips[prefix].sort(key=lambda clip: clip[0])
        if args.limit:
            clips[prefix] = clips[prefix][:args.limit]
    jobs = [(prefix, items, args.librivox, args.output) for prefix, items in clips.items() if items]
    rows, rejected = {"train": [], "validation": [], "test": []}, []
    with ProcessPoolExecutor(len(jobs)) as pool:
        for prefix, book_rows, book_rejected in pool.map(process_book, jobs):
            print(json.dumps({"book": prefix, "clips": len(clips[prefix]), "matched": len(book_rows), "rejected": len(book_rejected)}), flush=True)
            rejected += book_rejected
            for row in book_rows:
                item = BOOKS[prefix][0]
                row.update(voice_id=args.voice, split=split_of(row["id"]), origin="CSS10 French text, LibriVox full-band audio",
                           source_license="public-domain", source_url=SOURCE_URL.format(item))
                rows[row["split"]].append(row)
    for split, items in rows.items():
        with (args.output/f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in sorted(items, key=lambda r: r["id"]):
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
    (args.output/"rejected.json").write_text(json.dumps(rejected, indent=1))
    print(json.dumps({split: len(items) for split, items in rows.items()} | {"rejected": len(rejected)}))


if __name__ == "__main__":
    main()
