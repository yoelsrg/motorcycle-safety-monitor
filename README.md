<div align="center">

# Motorcycle Safety Monitor

**Detect excess riders and missing helmets in recorded video and live streams.**

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![YOLO11s](https://img.shields.io/badge/YOLO11s-Detection-6246D6)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![PyQt5](https://img.shields.io/badge/PyQt5-Desktop-23734D?logo=qt&logoColor=white)

[Detection examples](#detection-examples) · [Quick start](#quick-start) · [How it works](#how-it-works)

</div>

## Detection examples

| Excess riders | No helmet |
| :---: | :---: |
| [![Red box around a motorcycle carrying multiple people at an intersection](assets/excess-riders.jpg)](assets/excess-riders.jpg) | [![Red box around a scooter rider in a light shirt flagged for a missing helmet](assets/no-helmet.jpg)](assets/no-helmet.jpg) |
| Three or more people associated with one motorcycle | At least one rider flagged without a helmet |

The first image shows a red motorcycle carrying multiple riders at **14:29:38**. The second shows a rider in a light shirt on a scooter at **14:29:29**. Select either image for a larger view.

*CCTV footage from the intersection near Bintoro Market in Demak, Indonesia (Dishub Kabupaten Demak).*

The desktop dashboard tracks motorcycles across frames and keeps separate galleries for the two categories. You can pause a recording, seek to another frame, and review saved captures while monitoring continues.

> [!NOTE]
> Review each flag manually. Overlapping vehicles, pedestrians, occlusion and camera angle can affect which heads the system assigns to a motorcycle. The examples illustrate model output and do not measure accuracy.

## Quick start

### Request the model

The dashboard requires the custom-trained `final.pt` file. It is available **only by contacting the project owner** and is not included in this repository.

To request access, open a GitHub issue in this repository titled **Model access request**. Keep personal contact details out of public issues.

Once you receive `final.pt`, place it in the same folder as [detection.py](detection.py).

<details>
<summary>Verify the original checkpoint in PowerShell</summary>

```powershell
Get-FileHash .\final.pt -Algorithm SHA256
```

Expected SHA-256 for the original checkpoint

```text
996D676ACA62C024EEAF1A790B5860CDEACD1483DC07A3C410E74DD6EB17409D
```

</details>

### Install and launch

Open PowerShell in the project folder. The local test environment used Windows, Python 3.10 and an NVIDIA GTX 1650.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe detection.py
```

For NVIDIA acceleration, install a compatible CUDA build of PyTorch 2.6.0 and torchvision 0.21.0 in the virtual environment before installing [requirements.txt](requirements.txt). The local GPU test used CUDA 12.4 builds. The dashboard loads `final.pt` directly.

### Run a detection

1. Choose **Open Video File** and drop an MP4, AVI, MOV or MKV file into the upload area. Check the preview and select **Start Detection**. For a stream, select **Live Stream** and enter a supported URL.
2. Watch the live overlay. Cyan marks an unflagged motorcycle, green marks a helmet and orange marks a head without a detected helmet. A flagged motorcycle turns red.
3. Open **Excess Riders** or **No Helmet** to browse the saved frames. The trash button deletes the selected image from disk.

| Gallery | Local output folder |
| --- | --- |
| Excess Riders | `hasil_deteksi/penumpang_berlebih/` |
| No Helmet | `hasil_deteksi/tidak_pakai_helm/` |

## How it works

```mermaid
flowchart LR
    A[Video or stream] --> B[YOLO11s]
    B --> C[Track motorcycles by centroid]
    C --> D[Match heads to motorcycles]
    D --> E[Count riders]
    D --> F[Check helmets]
    E --> G[Vote across frames]
    F --> G
    G --> H[Save flagged frames]
```

YOLO runs with an image size of 1280 and a confidence threshold of 0.40. The two checks use separate Hungarian assignments. A no-helmet candidate must also pass a position check and reach at least 0.60 confidence.

The system counts positive observations within a rolling window for each tracked motorcycle. Stationary motorcycles require more observations before the system saves a capture.

| Category | Moving | Stationary |
| --- | ---: | ---: |
| Excess riders | 15 of 20 frames | 25 of 30 frames |
| No helmet | 12 of 15 frames | 17 of 20 frames |

Each track can trigger one capture per category. A motorcycle that meets both conditions can appear in both galleries.

## Data and model use

Use footage you have permission to process and share. Review captures for identifiable people and license plates before publication. Raw recordings, generated galleries and model files stay outside Git. The original checkpoint metadata identifies the [Ultralytics AGPL-3.0 license](https://ultralytics.com/license).
