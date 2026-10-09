import gzip
import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioRecord:
    cut_id: str
    audio_path: Path
    duration: float
    num_samples: int
    sampling_rate: int
    speaker: str
    text: str = ""


def _open_manifest(path):
    path = str(path)
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(
        path, encoding="utf-8"
    )


def resolve_audio_path(source, audio_root):
    source = Path(source)
    if source.is_absolute():
        return source

    parts = source.parts
    if "LibriSpeech" in parts:
        relative = Path(*parts[parts.index("LibriSpeech") + 1 :])
    else:
        relative = source
    return Path(audio_root) / relative


def read_lhotse_manifest(path, audio_root, max_records=0):
    records = []
    with _open_manifest(path) as stream:
        for line_number, line in enumerate(stream, 1):
            cut = json.loads(line)
            if cut.get("type") != "MonoCut":
                raise ValueError(
                    "{}:{} is not a MonoCut".format(path, line_number)
                )
            if cut.get("start", 0) != 0:
                raise ValueError(
                    "{}:{} has a non-zero cut start".format(path, line_number)
                )

            recording = cut["recording"]
            sources = recording["sources"]
            if len(sources) != 1 or sources[0].get("type") != "file":
                raise ValueError(
                    "{}:{} does not contain one file source".format(
                        path, line_number
                    )
                )
            supervisions = cut.get("supervisions", [])
            speaker = str(supervisions[0].get("speaker", "")) if supervisions else ""
            text = str(supervisions[0].get("text", "")) if supervisions else ""
            records.append(
                AudioRecord(
                    cut_id=cut["id"],
                    audio_path=resolve_audio_path(sources[0]["source"], audio_root),
                    duration=float(cut["duration"]),
                    num_samples=int(recording["num_samples"]),
                    sampling_rate=int(recording["sampling_rate"]),
                    speaker=speaker,
                    text=text,
                )
            )
            if max_records > 0 and len(records) >= max_records:
                break
    return records


def select_speaker_balanced(records, count, seed):
    if count <= 0 or count >= len(records):
        return list(records)

    by_speaker = defaultdict(list)
    for record in records:
        by_speaker[record.speaker or record.cut_id].append(record)

    rng = random.Random(seed)
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    for speaker_records in by_speaker.values():
        rng.shuffle(speaker_records)

    selected = []
    offset = 0
    while len(selected) < count:
        added = False
        for speaker in speakers:
            speaker_records = by_speaker[speaker]
            if offset < len(speaker_records):
                selected.append(speaker_records[offset])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        offset += 1
    return selected


def feature_path(audio_path, audio_root, features_root, extension):
    audio_path = Path(os.path.abspath(audio_path))
    audio_root = Path(os.path.abspath(audio_root))
    try:
        relative = audio_path.relative_to(audio_root)
    except ValueError:
        relative = Path(audio_path.name)
    return Path(features_root) / relative.with_suffix(extension)
