import json
import math
from pathlib import Path

from manifest_utils import read_lhotse_manifest


def evaluation_records(manifest, audio_root):
    return read_lhotse_manifest(manifest, audio_root)


def relative_audio_path(record, audio_root):
    return record.audio_path.resolve().relative_to(Path(audio_root).resolve())


def generated_path(record, audio_root, generated_root):
    relative = relative_audio_path(record, audio_root)
    return Path(generated_root) / relative.parent / (
        relative.stem + "_resynthesized.wav"
    )


def reference_path(record, audio_root, reference_root):
    relative = relative_audio_path(record, audio_root)
    return Path(reference_root) / relative.parent / (
        relative.stem + "_reference.wav"
    )


def load_completed(path, key="cut_id"):
    completed = {}
    path = Path(path)
    if not path.is_file():
        return completed
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            completed[value[key]] = value
    return completed


def metric_summary(values):
    values = [float(value) for value in values if math.isfinite(float(value))]
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "count": len(values),
        "mean": mean,
        "std": math.sqrt(variance),
        "min": min(values),
        "max": max(values),
    }


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)
