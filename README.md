# Audio-Visual Source Separation

This HSE DLA project separates a two-speaker mixture into two speech tracks.
The audio-only models take the mixture, and the audiovisual models also take a
synchronized mouth crop for each speaker. See the [AVSS assignment](https://github.com/markovka17/dla/blob/2026/project_avss/README.md).

## Example notebook

Open [demo.ipynb](demo.ipynb) in Colab, select a GPU runtime, and
run all cells to separate and score four bundled mixtures and benchmark the
selected model. In **Settings**, select `all` to compare all six checkpoints,
or point the notebook at a different dataset or output directory. The bundled
[demo data](examples/avss_demo/README.md) comes from the public Audio-Visual
Lombard Grid Speech Corpus and is for demonstration only.

## Installation


```bash
git clone https://github.com/Yaitco/HSE-project-avss.git
cd HSE-project-avss
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt huggingface_hub
```

## Model checkpoints

The commands use `av_convtasnet_600ep`, the best checkpoint by validation
SI-SNRi. To switch models, replace
that name with a checkpoint from the [results table](#validation-results).

```bash
bash scripts/download_models.sh
```
## Usage

### Inference

Replace `data/avss_data` with the path to your dataset, which should follow this structure:

```text
avss_data/
├── audio/
│   ├── mix/speaker1_speaker2.wav
│   ├── s1/speaker1_speaker2.wav    # optional for inference
│   └── s2/speaker1_speaker2.wav    # optional for inference
└── mouths/                         # needed only for audio-visual models
    ├── speaker1.npz
    └── speaker2.npz
```

Run inference on your dataset:
```bash
bash scripts/run_inference.sh data/avss_data saved/predictions av_convtasnet_600ep
```

Results will be written into `saved/predictions/<model>/custom/`

### Evaluation

Score saved tracks against `audio/s1` and `audio/s2`. The script reports
SI-SNRi, SDRi, wideband PESQ, and STOI.

```bash
python evaluate.py data/avss_data saved/predictions/av_convtasnet_600ep/custom
```

### Benchmark

Run on Kaggle GPU for submission timings. The benchmark uses the first mixture
in filename order. Use a two-second, 16 kHz mono mixture and its corresponding
mouth crops. The notebook can take a two-second excerpt from a longer clip.

```bash
python benchmark.py saved/hf_avss_models/av_convtasnet_600ep/inference.yaml data/avss_data
```

## Validation results

Published checkpoint results on 5,000 AVSS validation mixtures in FP32.

| Checkpoint | Input | SI-SNRi (dB) | SDRi (dB) | PESQ-WB | STOI |
| --- | --- | ---: | ---: | ---: | ---: |
| `convtasnet_200ep` | Audio | 11.93 | 12.31 | 2.12 | 0.900 |
| `sepformer_200ep` | Audio | 12.33 | 12.68 | 2.20 | 0.906 |
| `av_convtasnet_200ep` | Audio + video | 12.82 | 13.19 | 2.31 | 0.917 |
| `av_convtasnet_600ep` | Audio + video | 13.45 | 13.80 | 2.41 | 0.924 |
| `av_sepformer_200ep` | Audio + video | 12.61 | −4.59 | 2.16 | 0.917 |
| `ctcnet` | Audio + video | 13.42 | 13.82 | 2.53 | 0.926 |

The AV-SepFormer checkpoint produces a DC offset, which lowers its raw SDRi.
See the [published metrics and protocol](https://huggingface.co/YaItco/avss-models/tree/3f653e3da0e73239ee3974f667c86f67b17530e0).


## Reproducing training

Put the course dataset in `data/datasets/dla_dataset` with
`audio/{train,val}/{mix,s1,s2}` and `mouths/`.

The first five commands use the published training recipes. The trainer saves
the best validation checkpoint as `saved/<run_name>/model_best.pth`.

`convtasnet_200ep`

```bash
python train.py -cn conv_tasnet_dm_phase_cosine_200ep \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=convtasnet_200ep
```

`sepformer_200ep`

```bash
python train.py -cn sepformer_dm_phase_cosine_200ep \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=sepformer_200ep
```

`av_convtasnet_200ep`

```bash
python train.py -cn av_conv_tasnet_dm_phase_cosine_200ep \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=av_convtasnet_200ep \
  model.video_encoder.repo_dir=saved/hf_avss_models/common/lipreading-extractor
```

`av_convtasnet_600ep`

```bash
python train.py -cn av_conv_tasnet_dm_phase_cosine_600ep \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=av_convtasnet_600ep \
  model.video_encoder.repo_dir=saved/hf_avss_models/common/lipreading-extractor
```

`av_sepformer_200ep`

```bash
python train.py -cn av_sepformer_dm_phase_cosine_200ep \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=av_sepformer_200ep \
  model.visual_encoder.video_encoder.repo_dir=saved/hf_avss_models/common/lipreading-extractor
```

`ctcnet`

```bash
python train.py -cn ctcnet \
  data_dir=data/datasets/dla_dataset writer.mode=offline writer.run_name=ctcnet \
  trainer.n_epochs=170 trainer.epoch_len=1000 trainer.early_stop=0 \
  model.video_encoder.repo_dir=saved/hf_avss_models/common/lipreading-extractor \
  model.video_encoder.checkpoint_path=models/resnet18_mstcn_video.pth.tar
```


## Credits

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
The frozen mouth-video encoder comes from [Lipreading using Temporal Convolutional Networks](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks).

The project code is distributed under the [MIT license](LICENSE). The [bundled
extractor has its own license](https://huggingface.co/YaItco/avss-models/blob/3f653e3da0e73239ee3974f667c86f67b17530e0/common/lipreading-extractor/LICENSE).

## Generative AI Disclosure

We used OpenAI Codex (`gpt-6.2-sol`) to review the repository against the
course requirements, edit and test parts of [demo.ipynb](demo.ipynb), prepare
the bundled demo samples, and run inference, evaluation, and benchmark checks.
The user prompts from the submission review and notebook conversation are in
[Alex_Karachun_codexchat.md](Alex_Karachun_codexchat.md).
[YaItco_codexchat.md](YaItco_codexchat.md).
