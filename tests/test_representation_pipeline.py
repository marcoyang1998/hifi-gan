import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

from manifest_utils import (
    feature_path,
    read_lhotse_manifest,
    select_speaker_balanced,
)
from representation_dataset import RepresentationDataset
from representation_utils import load_representation
from utils import prune_checkpoints, save_checkpoint, scan_paired_checkpoints


def cut(cut_id, source, speaker):
    return {
        "id": cut_id,
        "start": 0,
        "duration": 1.0,
        "channel": 0,
        "supervisions": [{"speaker": speaker}],
        "recording": {
            "sources": [{"type": "file", "channels": [0], "source": source}],
            "sampling_rate": 16000,
            "num_samples": 16000,
            "duration": 1.0,
        },
        "type": "MonoCut",
    }


class RepresentationPipelineTest(unittest.TestCase):
    def test_manifest_resolution_and_balanced_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "cuts.jsonl.gz"
            speakers = ["a", "a", "b", "b", "c", "c"]
            with gzip.open(manifest, "wt", encoding="utf-8") as stream:
                for index, speaker in enumerate(speakers):
                    source = "download/LibriSpeech/dev-clean/{}.flac".format(index)
                    stream.write(json.dumps(cut(str(index), source, speaker)) + "\n")

            records = read_lhotse_manifest(manifest, root / "LibriSpeech")
            selected = select_speaker_balanced(records, 3, 1234)
            self.assertEqual(len(records), 6)
            self.assertEqual(len({record.speaker for record in selected}), 3)
            self.assertEqual(
                records[0].audio_path,
                root / "LibriSpeech" / "dev-clean" / "0.flac",
            )

    def test_bfloat16_feature_and_flac_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_root = root / "audio"
            features_root = root / "features"
            audio_path = audio_root / "dev-clean" / "sample.flac"
            audio_path.parent.mkdir(parents=True)
            sf.write(audio_path, np.zeros(16000, dtype=np.float32), 16000)

            stored_path = feature_path(
                audio_path, audio_root, features_root, ".safetensors"
            )
            stored_path.parent.mkdir(parents=True)
            save_file(
                {"features": torch.randn(46, 512).bfloat16()}, str(stored_path)
            )
            loaded = load_representation(stored_path, 512)
            self.assertEqual(loaded.shape, (512, 46))
            self.assertEqual(loaded.dtype, torch.float32)

            arguments = (
                [str(audio_path)],
                str(features_root),
                str(audio_root),
                12800,
                320,
                480,
                512,
                1024,
                80,
                1024,
                16000,
                0,
                8000,
            )
            train_item = RepresentationDataset(
                *arguments,
                feature_extension=".safetensors",
                split=True,
                shuffle=False
            )[0]
            valid_item = RepresentationDataset(
                *arguments,
                feature_extension=".safetensors",
                split=False,
                shuffle=False
            )[0]
            self.assertEqual(train_item[0].shape, (512, 40))
            self.assertEqual(train_item[1].shape, (12800,))
            self.assertEqual(train_item[3].shape, (80, 40))
            self.assertEqual(valid_item[0].shape, (512, 46))
            self.assertEqual(valid_item[1].shape, (14720,))

    def test_atomic_paired_checkpoint_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            for step in (1, 2, 3, 10, 20):
                save_checkpoint(
                    str(Path(directory) / "g_{:08d}".format(step)), {"step": step}
                )
                save_checkpoint(
                    str(Path(directory) / "do_{:08d}".format(step)), {"step": step}
                )
            prune_checkpoints(directory, keep_last=2, milestone_interval=10)
            generator, discriminator = scan_paired_checkpoints(directory)
            self.assertTrue(generator.endswith("g_00000020"))
            self.assertTrue(discriminator.endswith("do_00000020"))
            self.assertFalse((Path(directory) / "g_00000003").exists())
            self.assertTrue((Path(directory) / "g_00000010").exists())


if __name__ == "__main__":
    unittest.main()
