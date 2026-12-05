<h1 align="center">ARBET · HAR Studio</h1>

<p align="center">
  <b>Human action recognition module of ARBET, an AI framework for video analytics published at IEEE ICAIRA 2026</b>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/ICAIRA72375.2026.11768421"><img alt="IEEE Xplore" src="https://img.shields.io/badge/IEEE%20Xplore-ICAIRA%202026-00629B?logo=ieee&logoColor=white"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="TensorFlow / Keras" src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="PySide6" src="https://img.shields.io/badge/PySide6%20(Qt)-41CD52?logo=qt&logoColor=white">
</p>

---

## Paper

**ARBET: A Unified AI Framework for Video Dataset Generation, Human Action Recognition, Character Animation, and Robotic Simulation**<br>
*2026 International Conference on Artificial Intelligence Research and Application (ICAIRA)*, Istanbul, Türkiye, 2–4 September 2026, pp. 1471–1481.<br>
DOI: [10.1109/ICAIRA72375.2026.11768421](https://doi.org/10.1109/ICAIRA72375.2026.11768421) · presented at the conference ([certificate of participation](docs/ICAIRA-2026-certificate.pdf)).

ARBET (Action Recognition Behavior Engineering Tool) is a desktop framework that brings the whole video-AI workflow into one place: labeling videos, building datasets, extracting features, training and comparing action recognition models, and passing recognized actions on to 3D character animation and humanoid robot simulation.

This repository covers the **human action recognition (HAR) module**: the part of ARBET that takes a video and says which action is happening in it.

## My role

I led the two-person HAR team (with **Mustafa Al-Muhammed Al-Kedru**). Each author of the paper owned a different module; ours was HAR:

- **Data pipeline:** turned raw videos into model-ready tensors (frame sampling, resizing, center cropping, normalization, optical flow) and extracted transfer-learning features with ImageNet-pretrained CNNs.
- **Training and evaluation:** trained four architectures on UCF101 and KTH, tested them and compared their accuracy.
- **Desktop app:** built *HAR Studio*, the PySide6 application in this repository, which runs every model on a user's video.

## Conference certificate

The paper was presented at ICAIRA 2026 in Istanbul (2–4 September 2026). Certificate of participation signed by the General Chair, Prof. Dr. İlhami Çolak ([PDF](docs/ICAIRA-2026-certificate.pdf)):

<p align="center">
  <a href="docs/ICAIRA-2026-certificate.pdf"><img src="docs/ICAIRA-2026-certificate.jpg" alt="ICAIRA 2026 certificate of participation for the ARBET paper" width="640"></a>
</p>

## How it works

```mermaid
flowchart LR
    V[Input video] --> F[Frame extraction<br/>OpenCV]
    F --> A[128x128 RGB]
    F --> B[224x224 RGB<br/>center crop]
    F --> C[80x60 grayscale<br/>+ Farneback optical flow]
    A --> D1[DenseNet121<br/>1024-d per frame]
    B --> D2[InceptionV3<br/>2048-d per frame]
    D1 --> M1[Transformer encoder]
    D2 --> M2[CNN-GRU]
    D2 --> M3[CNN-LSTM]
    C --> M4[Two-Stream 3D CNN]
    M1 & M2 & M3 & M4 --> P[Predicted action<br/>+ confidence + top classes]
```

Every model shares the same preprocessing step: frames are read once with OpenCV and prepared in the format each network expects.

## Models

| Model | Feature extractor | Input | Temporal model |
|-------|-------------------|-------|----------------|
| **Transformer** | DenseNet121 (ImageNet), 1024-d | 20 frames, 128×128 | positional embedding + Transformer encoder (custom Keras layers), global max pooling, dropout 0.5, softmax |
| **CNN-GRU** | InceptionV3 (ImageNet), 2048-d | up to 20 frames, 224×224 | GRU 16 → 8 units, dropout 0.4, dense classifier |
| **CNN-LSTM** | InceptionV3 (ImageNet), 2048-d | up to 20 frames, 224×224 | LSTM 32 → 16 units, dense classifier |
| **Two-Stream 3D CNN** | learned end to end | 30 frames, 80×60 grayscale | spatial stream (frames) + temporal stream (Farneback optical flow magnitude) |

## Results

Published results (accuracy, from the paper):

| Model | Dataset | Classes | Accuracy |
|-------|---------|--------:|---------:|
| **Transformer + DenseNet121** | UCF101 subset | 5 | **89.29%** |
| CNN-LSTM + InceptionV3 | UCF101 subset | 5 | 55.80% |
| CNN-GRU + InceptionV3 | UCF101 subset | 5 | 52.68% |
| Two-Stream 3D CNN | KTH | 6 | 83.33% |

UCF101 classes used: CricketShot, PlayingCello, Punch, ShavingBeard, TennisSwing (about 594 training and 224 test videos, 70/30 split).<br>
KTH classes: boxing, hand clapping, hand waving, jogging, running, walking.

**Why the Transformer wins:** self-attention lets every frame look at every other frame directly, so long-range motion patterns are captured in one step. The GRU and LSTM models read frames one by one, and information from early frames fades before the final prediction; the small training set also limited them. On KTH, adding optical flow gave the Two-Stream model motion information that plain frames do not show.

## HAR Studio (desktop app)

`main.py` is the desktop application of the module:

- **Three-step selection:** dataset → feature extractor → model, with a check that only valid combinations can run
- **Video player:** open, play, pause, seek and scrub through `.mp4`, `.avi`, `.mov` and `.mkv` files
- **Video metadata:** resolution, frame rate, frame count, duration, file size, current frame and time
- **Background inference:** models run in a separate thread (`QThread`), so the window never freezes
- **Results panel:** predicted action, confidence and the top 3 classes
- **System log** and model status (which trained models were found)

This version of the app is set up for a 10-class UCF101 subset and the 6-class KTH set. The published numbers above come from the 5-class experiments.

## Repository contents

| File | Purpose |
|------|---------|
| `main.py` | HAR Studio desktop application (GUI, preprocessing, inference for all four models) |
| `check_setup.py` | Checks which datasets and trained models are present |
| `requirements.txt` | Python dependencies |
| `docs/` | ICAIRA 2026 certificate of participation (PDF and preview image) |

**Not included**, following the research group's sharing policy: training scripts, trained model weights and the datasets.
UCF101 and KTH are public and can be downloaded from their official websites.

## Running the app

```bash
pip install -r requirements.txt
python check_setup.py    # shows which model files are missing
python main.py
```

The app needs the trained model files (`action_model.h5`, `action_model_gru.h5`, `action_model_lstm.h5`, `action_model_twostream.h5`) next to `main.py`. These are not part of this repository; without them the window opens but the analysis button stays disabled.

## Citation

Please cite the paper using the **Cite This** button on its [IEEE Xplore page](https://ieeexplore.ieee.org/document/11768421).

## License

Copyright © 2026 Mohamed Yehia Ismail Abdelrahman. All rights reserved.
The code is shared for reference and portfolio purposes.
