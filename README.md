# On-Device Gesture Recognition Touchpad Using Vibration Sensors

**English** | [한국어](README.ko.md)

A touchpad that recognizes seven hand gestures from nothing but the vibrations picked up by piezo sensors under an acrylic plate. Recording, inference and output all run on a single Raspberry Pi 4B.

Built as the term project for the On-Device AI course at the University of Seoul.

- Slides (Korean): [`final_presentation.pdf`](final_presentation.pdf)
- Training code: [`ondevice_train.ipynb`](ondevice_train.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hjhj6411/ondevice/blob/main/ondevice_train.ipynb)

## At a glance

| Item | Details |
| --- | --- |
| Gestures | Swipe in four directions (left, right, up, down), tap, knock, no input |
| Sensors | 3 piezo discs (left, bottom and top of the plate) |
| Signal input | Microphone inputs of 3 USB sound cards, 48 kHz |
| Device | Raspberry Pi 4B (32-bit OS, TensorFlow Lite 2.4.1, C/C++) |
| Model | 1D CNN, about 19k parameters, 84 KB |
| Inference time | 1.3 ms per window, 6.4 ms for the 5-window average |
| Accuracy | 73.1% (7 classes; trained on one recording session, tested on the other) |
| Output | I2C LCD, 8×8 LED matrix |

## How it works

```
Acrylic plate (430 × 430 × 3 mm)
   └ 3 piezo sensors ── 3 USB sound cards ── Raspberry Pi 4B ── LCD / LED
                                               │
                                               ├ band-pass 225–375 Hz, downsample to 1 kHz
                                               ├ detect the onset and cut a 1 s window
                                               ├ classify with a 1D CNN (average over 5 shifted windows)
                                               └ show "?" when confidence is below 0.6
```

The signal is not converted into a spectrogram image. The waveform goes into the model as it is: a `1000 × 4` array holding one second at 1 kHz for each sensor channel. The channel of the missing right sensor is filled with zeros.

![From recording to model input](assets/preprocessing.png)

The figure shows how one left swipe becomes a model input. The regular pattern in the raw signal is 60 Hz mains hum, which disappears once only 225–375 Hz is kept. (Figure labels are in Korean.)

![Model input for each gesture](assets/gesture_inputs.png)

Model inputs for each gesture, drawn from real recordings on our plate.

## Data

**Public dataset (pre-training)**

- F. Hettstedt et al., "Data for: Towards an End-To-End System for Real-Time Gesture Recognition from Surface Vibrations", Zenodo, 2026. [doi:10.5281/zenodo.20408458](https://doi.org/10.5281/zenodo.20408458) (CC BY 4.0)
- 15 users × 10 sessions × 6 gestures × 10 repetitions = 9,000 samples. 4 channels, 1 kHz, 1 s each.
- The first notebook cell downloads it. It is 1.24 GB and takes about 8 minutes.

**Our own recordings (fine-tuning)**

- 175 samples recorded on the Pi (7 classes × 25 repetitions, two sessions, one person).
- 48 kHz, 4-channel wav, 2.5 s each.
- Not included in this repository.

## Model and training

| Layer | Setting | Output length |
| --- | --- | --- |
| Input | 1 s × 4 channels | 1000 |
| Conv1D | 16 filters, kernel 7, stride 2 | 500 |
| Separable Conv1D + max pooling × 5 | 32, 32, 64, 64, 64 filters, kernel 5 | 15 |
| Separable Conv1D | 64 filters, kernel 5 | 15 |
| Global average pooling | average over time | 64 values |
| Dense + softmax | 7 class probabilities | 7 |

Every convolution is followed by batch normalization and ReLU.

Training has two stages.

1. **Pre-training.** The right-sensor channel of the public data is set to zero and the model learns the six gestures. Adam, learning rate 0.001, batch size 64, early stopping on validation loss. Validation accuracy 92.8%.
2. **Fine-tuning.** The last layer is replaced with a 7-class layer and the model is trained again on our recordings: first the new layer only (learning rate 0.001, 40 epochs), then all layers (learning rate 0.0003, 120 epochs). Batch normalization statistics stay frozen.

During training each window is shifted randomly within ±100 ms and a small amount of noise is added. The trained model is converted to TFLite and copied to the Pi.

## Results

**Experiment 1. Model architecture** (public data, 5-fold split by user, accuracy on unseen users)

| Condition | Accuracy | Left↔right confusions | Up↔down confusions |
| --- | --- | --- | --- |
| Narrow receptive field | 83.5% ± 4.0 | 229 | 319 |
| Wide receptive field (chosen) | 87.4% ± 2.5 | 105 | 190 |
| Wide receptive field + 5-window average | 88.1% | - | - |

Swipe direction shows up as timing differences between sensors that span tens to hundreds of milliseconds. Letting the model see a longer stretch of time at once cut direction confusions from 548 to 295.

**Experiment 2. Number of sensors** (one sensor channel of the public data set to zero, same model retrained)

| Condition | Accuracy | vs. 4 sensors | Left↔right confusions | Up↔down confusions |
| --- | --- | --- | --- | --- |
| 4 sensors | 87.5% | baseline | 53 | 98 |
| No right sensor (chosen) | 85.8% | −1.7 pp | 164 | 124 |
| No top sensor | 83.7% | −3.8 pp | 80 | 259 |
| No bottom sensor | 83.2% | −4.3 pp | 51 | 281 |

The original plan used four sensors. The USB controller of the Pi 4 could record from only three of these sound cards at the same time, so one sensor had to go, and this experiment decided which one.

**On our own plate**

| Condition | Accuracy |
| --- | --- |
| Public-data model as is (6 classes) | 20.0% |
| Fine-tuned on our recordings (7 classes, tested on the other session) | 73.1% |

The model trained only on public data answered "swipe down" for almost every gesture on our plate. The plate, the way the sensors are attached and the sound cards are all different, so the vibrations look different. Fine-tuning on our 175 recordings raised accuracy to 73.1%. Knock was correct in all 25 cases; swipe right and tap were the weakest at 15 of 25.

## Notebook guide

`ondevice_train.ipynb` is a working log, kept in the order the work was done. Early attempts, such as the first small model and code that was later fixed, are still in it. The parts behind the final results are:

| Content | Cells (counted from the top) |
| --- | --- |
| Downloading the public data and checking its structure | 2–4 |
| Finding the channel positions, building the preprocessing filters | 12–15 |
| Experiment 1: model architecture (5-fold) | 17–21 |
| Experiment 2: 4 sensors vs. 3 | 24 |
| Pre-training for 3 sensors and TFLite conversion | 25 |
| Fine-tuning on our recordings, saving the final model | 26–29 |

It was run on a Colab GPU runtime (TensorFlow 2.21, Keras 3). The fine-tuning cells need our recordings in the Google Drive folder `vibration_project/our_data/`. Comments and printed output in the notebook are in Korean.

## Limitations

- With no right sensor, left and right swipes are the weakest gestures.
- Our recordings are only 175 samples from one person, so accuracy may be lower for other users.
- A very light gesture is classified as "no input".
- A result appears about 0.9 s after the gesture starts. Most of that is waiting for one second of signal to arrive.

## References

1. F. Hettstedt, C. Giese, T. Ling, K. Yasumoto, G. Schiele, A. Erbslöh, "Towards an End-To-End System for Real-Time Gesture Recognition from Surface Vibrations," arXiv:2605.10110, 2026.
2. K. Shibata, T. Ling, C. Qian, T. Matsui, H. Suwa, K. Yasumoto, G. Schiele, "Enabling Vibration-Based Gesture Recognition on Everyday Furniture via Energy-Efficient FPGA Implementation of 1D Convolutional Networks," IEEE AIoT, 2025. arXiv:2510.23156.
3. M. Yoshida et al., "Smatable: A Vibration-Based Sensing Method for Making Ordinary Tables Touch-Interfaces," IEEE Access, vol. 11, 2023.

## Authors

Hyunjun Cho, [teammate name] (University of Seoul)
