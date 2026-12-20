<div align="center">

# Motorcycle Safety Monitor

**Detect motorcycles carrying three or more people and riders without helmets in CCTV footage.**

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![YOLO11s](https://img.shields.io/badge/YOLO11s-Detection-6246D6)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![PyQt5](https://img.shields.io/badge/PyQt5-Desktop-23734D?logo=qt&logoColor=white)

[Detection results](#detection-results) · [Setup](#setup) · [Using the dashboard](#using-the-dashboard) · [Detection pipeline](#detection-pipeline)

</div>

I built this desktop application as part of my thesis research on motorcycle safety. At a busy intersection, two motorcycles can briefly overlap in the camera's view. To reduce false alerts, the application tracks each motorcycle across frames and checks for repeated detections before saving an image.

## Detection results

| Three or more people on one motorcycle | Rider without a helmet |
| :---: | :---: |
| [![A red box highlights a motorcycle carrying three people](assets/excess-riders.jpg)](assets/excess-riders.jpg) | [![A red box highlights a scooter rider without a helmet](assets/no-helmet.jpg)](assets/no-helmet.jpg) |

*CCTV footage from the intersection near Bintoro Market in Demak, Indonesia. Source: Dishub Kabupaten Demak.*

**Check each alert against the original footage.** When vehicles overlap, the detector can count someone on a nearby motorcycle as a passenger. A poor camera angle can also hide a helmet. These examples show what the dashboard saves. Model accuracy requires a separate evaluation on labeled footage.

## Setup

### Model weights

The dashboard requires `final.pt`, which is available directly from me. [Request the model weights](https://github.com/yoelsrg/motorcycle-safety-monitor/issues/new?title=Model%20access%20request) through GitHub Issues. Issues are public, so please leave out personal contact information.

Save `final.pt` in the same folder as [detection.py](detection.py).

<details>
<summary>Verify the downloaded file in PowerShell</summary>

Run the following command and compare the result with the SHA-256 hash of the original file.

```powershell
Get-FileHash .\final.pt -Algorithm SHA256
```

```text
996D676ACA62C024EEAF1A790B5860CDEACD1483DC07A3C410E74DD6EB17409D
```

</details>

### Install and run on Windows

I tested the application with Python 3.10 and an NVIDIA GeForce GTX 1650. Open PowerShell in the project folder and create a virtual environment.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

For NVIDIA GPU support, install CUDA-compatible builds of PyTorch 2.6.0 and torchvision 0.21.0 in this environment before continuing. I used the CUDA 12.4 builds.

Install the [dependencies](requirements.txt) and launch the dashboard from the same folder.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe detection.py
```

## Using the dashboard

- **Recorded video** — Choose **Open Video File**, select an MP4, AVI, MOV or MKV file, then click **Start Detection**. You can pause playback or use the timeline to revisit a scene.
- **Live stream** — Choose **Live Stream** and enter a supported stream URL.

The dashboard draws a cyan box around each motorcycle. The box turns red when either check triggers an alert. Green boxes indicate helmets, and orange boxes indicate heads where the model detected no helmet.

Open either gallery to review saved images. The trash button also deletes the selected image from disk.

| Gallery | What triggers an alert | Output folder |
| --- | --- | --- |
| **Excess Riders** | Three or more people, including the driver | `hasil_deteksi/penumpang_berlebih/` |
| **No Helmet** | At least one person riding without a helmet | `hasil_deteksi/tidak_pakai_helm/` |

## Detection pipeline

```mermaid
flowchart TD
    A[Detect motorcycles and heads with YOLO11s] --> B[Track motorcycles across frames]
    B --> C[Match heads to motorcycles]
    C --> D[Count riders]
    C --> E[Check helmet use]
    D --> F[Count detections across recent frames]
    E --> F
    F --> G[Save an image when the threshold is met]
```

YOLO11s detects three classes: `motorcycle`, `helmet` and `no_helmet`. The detector uses `imgsz=1280` and a confidence threshold of 0.40. It tracks motorcycles by comparing the centers of their bounding boxes across frames.

The rider count and helmet checks each use the Hungarian algorithm to match heads to motorcycles. For the helmet check, a `no_helmet` detection must score at least 0.60 and fall within the expected head region for that motorcycle.

### When does the dashboard save an image?

Each check counts how often the same condition appears in recent frames. For example, a moving motorcycle triggers an **Excess Riders** alert when the detector counts at least three people in 15 of the last 20 frames. Those frames don't have to be consecutive.

| Check | Moving motorcycle | Stationary motorcycle |
| --- | ---: | ---: |
| Excess Riders | 15 of 20 frames | 25 of 30 frames |
| No Helmet | 12 of 15 frames | 17 of 20 frames |

The dashboard saves at most one image per category for each tracking ID. The same motorcycle can appear in both galleries.

## Footage and model use

Only share footage you have permission to publish. Check saved images for identifiable faces and license plates before sharing them. The original model weights reference the [Ultralytics AGPL-3.0 license](https://ultralytics.com/license).

Developed by [Yoel Siregar](https://github.com/yoelsrg).
