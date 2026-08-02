# HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis

### Jungil Kong, Jaehyeon Kim, Jaekyoung Bae

In our [paper](https://arxiv.org/abs/2010.05646), 
we proposed HiFi-GAN: a GAN-based model capable of generating high fidelity speech efficiently.<br/>
We provide our implementation and pretrained models as open source in this repository.

**Abstract :**
Several recent work on speech synthesis have employed generative adversarial networks (GANs) to produce raw waveforms. 
Although such methods improve the sampling efficiency and memory usage, 
their sample quality has not yet reached that of autoregressive and flow-based generative models. 
In this work, we propose HiFi-GAN, which achieves both efficient and high-fidelity speech synthesis. 
As speech audio consists of sinusoidal signals with various periods, 
we demonstrate that modeling periodic patterns of an audio is crucial for enhancing sample quality. 
A subjective human evaluation (mean opinion score, MOS) of a single speaker dataset indicates that our proposed method 
demonstrates similarity to human quality while generating 22.05 kHz high-fidelity audio 167.9 times faster than 
real-time on a single V100 GPU. We further show the generality of HiFi-GAN to the mel-spectrogram inversion of unseen 
speakers and end-to-end speech synthesis. Finally, a small footprint version of HiFi-GAN generates samples 13.4 times 
faster than real-time on CPU with comparable quality to an autoregressive counterpart.

Visit our [demo website](https://jik876.github.io/hifi-gan-demo/) for audio samples.


## Pre-requisites
1. Python >= 3.6
2. Clone this repository.
3. Install python requirements. Please refer [requirements.txt](requirements.txt)
4. Download and extract the [LJ Speech dataset](https://keithito.com/LJ-Speech-Dataset/).
And move all wav files to `LJSpeech-1.1/wavs`


## Training
```
python train.py --config config_v1.json
```
To train V2 or V3 Generator, replace `config_v1.json` with `config_v2.json` or `config_v3.json`.<br>
Checkpoints and copy of the configuration file are saved in `cp_hifigan` directory by default.<br>
You can change the path by adding `--checkpoint_path` option.

Validation loss during training with V1 generator.<br>
![validation loss](./validation_loss.png)

## Pretrained Model
You can also use pretrained models we provide.<br/>
[Download pretrained models](https://drive.google.com/drive/folders/1-eEYTB5Av9jNql0WGBlRoi-WH2J7bp5Y?usp=sharing)<br/> 
Details of each folder are as in follows:

|Folder Name|Generator|Dataset|Fine-Tuned|
|------|---|---|---|
|LJ_V1|V1|LJSpeech|No|
|LJ_V2|V2|LJSpeech|No|
|LJ_V3|V3|LJSpeech|No|
|LJ_FT_T2_V1|V1|LJSpeech|Yes ([Tacotron2](https://github.com/NVIDIA/tacotron2))|
|LJ_FT_T2_V2|V2|LJSpeech|Yes ([Tacotron2](https://github.com/NVIDIA/tacotron2))|
|LJ_FT_T2_V3|V3|LJSpeech|Yes ([Tacotron2](https://github.com/NVIDIA/tacotron2))|
|VCTK_V1|V1|VCTK|No|
|VCTK_V2|V2|VCTK|No|
|VCTK_V3|V3|VCTK|No|
|UNIVERSAL_V1|V1|Universal|No|

We provide the universal model with discriminator weights that can be used as a base for transfer learning to other datasets.

## Fine-Tuning
1. Generate mel-spectrograms in numpy format using [Tacotron2](https://github.com/NVIDIA/tacotron2) with teacher-forcing.<br/>
The file name of the generated mel-spectrogram should match the audio file and the extension should be `.npy`.<br/>
Example:
    ```
    Audio File : LJ001-0001.wav
    Mel-Spectrogram File : LJ001-0001.npy
    ```
2. Create `ft_dataset` folder and copy the generated mel-spectrogram files into it.<br/>
3. Run the following command.
    ```
    python train.py --fine_tuning True --config config_v1.json
    ```
    For other command line options, please refer to the training section.


## Inference from wav file
1. Make `test_files` directory and copy wav files into the directory.
2. Run the following command.
    ```
    python inference.py --checkpoint_file [generator checkpoint file path]
    ```
Generated wav files are saved in `generated_files` by default.<br>
You can change the path by adding `--output_dir` option.


## Inference for end-to-end speech synthesis
1. Make `test_mel_files` directory and copy generated mel-spectrogram files into the directory.<br>
You can generate mel-spectrograms using [Tacotron2](https://github.com/NVIDIA/tacotron2), 
[Glow-TTS](https://github.com/jaywalnut310/glow-tts) and so forth.
2. Run the following command.
    ```
    python inference_e2e.py --checkpoint_file [generator checkpoint file path]
    ```
Generated wav files are saved in `generated_files_from_mel` by default.<br>
You can change the path by adding `--output_dir` option.

## Resynthesis from spear_gen representations

This fork can train a 16 kHz HiFi-GAN conditioned on the 512-dimensional,
approximately 50 Hz output of `spear_gen`. The encoder checkpoint is loaded with
the architecture used by the 95M `spear_gen` experiment and inference calls its
`forward_encoder` equivalent on 128-bin fbanks. The encoder is frozen and its
features are precomputed so it is not copied into every GAN DataLoader worker.

Feature extraction needs the `unified_encoder` environment (including `k2`,
`lhotse`, and `torchaudio`) and its source checkout:

```
conda activate encoder
python extract_spear_features.py \
  --checkpoint /storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen/exp-95m-uni-v2-spear-cb8-csz1024-ds1-w2v2-token-mixing/iter-100000-avg-2.pt \
  --encoder-repo /storage/home/yangxiaoyu/workspace/unified_encoder \
  --input-wavs-dir /path/to/16k/wavs \
  --input-file /path/to/training.txt \
  --output-dir /path/to/spear_features \
  --device cuda
```

Run the command again for a separate validation file if its audio is not already
covered. Relative audio paths are preserved below the feature output directory.
Each `.npy` is stored as `(frames, 512)`.

Train with the representation-specific 16 kHz configuration:

```
python train.py \
  --config config_spear_16k.json \
  --input_wavs_dir /path/to/16k/wavs \
  --input_features_dir /path/to/spear_features \
  --input_training_file /path/to/training.txt \
  --input_validation_file /path/to/validation.txt \
  --checkpoint_path cp_hifigan_spear
```

The generator has 512 input channels and an upsampling ratio of 320 samples per
frame. Waveform targets start 480 samples into the source audio to account for
the fbank and convolutional-subsampling receptive field. Generated duration is
the number of encoder frames multiplied by 20 ms, so frontend boundary context
is not synthesized.

Resynthesize either precomputed representations:

```
python inference_spear.py \
  --checkpoint-file cp_hifigan_spear/g_00100000 \
  --input-features-dir /path/to/features \
  --output-dir generated_speech \
  --device cuda
```

or waveforms end to end in the encoder environment:

```
python inference_spear.py \
  --checkpoint-file cp_hifigan_spear/g_00100000 \
  --input-wavs-dir /path/to/wavs \
  --encoder-checkpoint /path/to/iter-100000-avg-2.pt \
  --encoder-repo /storage/home/yangxiaoyu/workspace/unified_encoder \
  --output-dir generated_speech \
  --device cuda
```

### Full LibriSpeech CB256 experiment

The repository includes a resumable experiment for the 961-hour LibriSpeech
training manifest and the following encoder checkpoint:

```
/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen/exp-95m-uni-v2-spear-cb8-csv256-ds1-w2v2-token-mixing/iter-100000-avg-2.pt
```

Features are extracted with BF16 inference and stored without conversion as
BF16 safetensors. Training converts them to float32 at load time. Outputs are
kept outside the repository under:

```
/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
```

Submit the stages in order. The extraction and training stages are idempotent;
resubmit them after a time limit to continue from completed features or the
latest paired checkpoint.

```
mkdir -p /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs
bash run/submit_librispeech_spear_cb256.sh smoke
bash run/submit_librispeech_spear_cb256.sh extract
bash run/submit_librispeech_spear_cb256.sh verify
bash run/submit_librispeech_spear_cb256.sh train
```

After the smoke stage succeeds, the remaining stages can also be dependency
chained with `bash run/submit_librispeech_spear_cb256.sh all`.

The production job uses eight A100 GPUs, a total batch size of 16, 200 fixed
speaker-balanced dev-clean cuts, validation and checkpointing every 5,000
steps, and stops at 200,000 completed optimizer steps. It retains the latest
five checkpoint pairs and milestones at every 50,000 steps.

Test-set synthesis and objective evaluation use PESQ-WB, ViSQOL v3.3.3 speech
mode, and the UTMOS22 Strong model. Install the external evaluation tools once,
then submit the GPU synthesis/UTMOS stage and dependent CPU metric stage:

```
bash run/submit_librispeech_spear_cb256.sh test-eval
```

Generated WAVs, aligned references, per-utterance scores, and clean/other JSON
summaries are written below the experiment's `evaluation/` directory.


## Acknowledgements
We referred to [WaveGlow](https://github.com/NVIDIA/waveglow), [MelGAN](https://github.com/descriptinc/melgan-neurips) 
and [Tacotron2](https://github.com/NVIDIA/tacotron2) to implement this.
