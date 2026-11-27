# Hybrid Edge-Station Video Surveillance: Temporally Decoupled YOLOv8–GridShift Tracking and 2-DOF ESP32-CAM Pan-Tilt Turret

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Platform: ESP32](https://img.shields.io/badge/Hardware-ESP32--CAM%20%2B%20PCA9685-teal.svg)](hardware_cad/BOM_and_Wiring.md)

Official open-source code, embedded ESP32 firmware, 3D-printable CAD models (STL / OpenSCAD), and reproducible evaluation scripts for the research article:

> **Hybrid Edge-Station Video Surveillance: Temporally Decoupled YOLOv8–GridShift Tracking and Pan-Tilt Turret**  
> *Jean Alexander Arosquipa Ccama and Crystopher Eduardo Maldonado Vilca*  
> Professional School of Electronic Engineering, Universidad Nacional de San Agustín de Arequipa (UNSA), Arequipa, Peru.

---

## 1. Overview

Running dense frame-by-frame convolutional multi-object tracking (`K = 1` at `640×640`) on CPU-only edge stations exceeds real-time frame budgets (`>50 ms/frame` at `20 FPS`), while downscaling continuous detection to `320×320` severely degrades accuracy on medium-range pedestrians (`46.1% MOTA`).

This repository provides a complete, reproducible hardware-software surveillance platform combining:
1. **Temporally Decoupled YOLOv8n–GridShift (`K = 5`) Pipeline:** Runs `YOLOv8n` (`640 px`) on keyframes with an active-track chromatic-loss guard (`20.3%` invocations on the 6-sequence benchmark; exact `20.0%` on empty scenes) and tracks intermediate frames via scale-adaptive anisotropic **GridShift** (`8×8` ROI, `M_max = 2`) coupled to a constant-velocity **2D Kalman filter** with clean mode-dependent measurement covariance (`R_YOLO = 4.0 I_2`, `R_GS = 16.0 I_2`).
2. **Non-Square Polygon Intrusion Verification at the Feet Contact Point:** Combines an `O(1)` AABB pre-filter with **Jordan ray-casting** anchored at the bounding-box bottom center `p_feet = ((x1 + x2)/2, y2)` (`z = 0`), eliminating torso projective parallax in static Sentry mode.
3. **US$30.70 Wireless 2-DOF ESP32-CAM Turret (Excluding Host PC):** Dual-port HTTP/MJPEG SoftAP firmware (`TCP :80` SCCB control, `TCP :81` QVGA MJPEG stream @ `20 FPS`, `Last-Frame-Wins` unit buffer) and a disjoint Sentry/Pursuit PD controller driving an `ESP32 DevKit V1 + PCA9685` (`12-bit PWM @ 166.7 Hz`) on an independent `5 V / 3 A` power rail.

---

## 2. Repository Structure

```text
ESP32CAM-YOLOv8-GridShift/
├── src/
│   ├── procesar_video_avanzado.py       # Core YOLOv8n-GridShift (K=5) + 2D Kalman + Jordan Ray-Casting + PD FSM
│   ├── vigilancia_en_vivo.py            # Live SoftAP TCP MJPEG Last-Frame-Wins surveillance client
│   ├── pipeline_esp32cam_completo.py    # End-to-end ESP32-CAM capture & offline audit pipeline
│   ├── grabar_esp32cam.py               # Raw MJPEG stream recorder with frame-rate telemetry
│   ├── probar_conexion_esp32.py         # Dual-port (:80/:81) connectivity & latency diagnostic tool
│   ├── dibujar_zonas_interactivas.py    # Interactive non-square polygon zone configuration GUI
│   └── config_esp32cam.json             # Default SoftAP network, ROI, Kalman, and PD parameters
├── benchmarks/
│   ├── run_fair_baselines_ieee.py       # Reproducible benchmark: 8 baselines, IoU>=0.50, global IDF1, timeit
│   ├── fair_baselines_ieee_results.json # Verified 6-sequence fair-baseline & timeit micro-benchmark logs
│   ├── native_4thread_results.json      # Verified 4-thread CPU latency (Mean/Median/P95/P99) & paced 20 FPS logs
│   └── corpus_70_videos_audit.md        # Frame-by-frame audit summary across 70 video sequences (73,710 frames)
├── firmware/
│   ├── node1_esp32cam/                  # ESP32-CAM dual-port SoftAP MJPEG + SCCB firmware (Arduino / ESP-IDF)
│   └── node2_ptz_pca9685/               # ESP32 DevKit V1 + NXP PCA9685 12-bit PWM 2-DOF servo controller
├── hardware_cad/
│   ├── stl/                             # 6 printable 3D STL structural components (PLA/PETG, 0.2 mm layer)
│   ├── openscad/camera_mount_parts.scad # Parametric OpenSCAD source
│   ├── BOM_and_Wiring.md                # US$30.70 Bill of Materials and power-rail specification
│   └── wiring_diagram.png               # Tri-node wiring and independent 5 V / 3 A servo rail diagram
├── requirements.txt
└── LICENSE                              # MIT License
```

---

## 3. Quick Start & Reproducing Benchmarks

### Installation
```bash
pip install -r requirements.txt
```
*(Public pretrained COCO weights `yolov8n.pt` are automatically downloaded by Ultralytics on first run).*

### Run Live Surveillance with ESP32-CAM SoftAP
1. Flash `firmware/node1_esp32cam/esp32cam_ap_control.ino` to the AI-Thinker ESP32-CAM and `firmware/node2_ptz_pca9685/servo_controller.ino` to the ESP32 DevKit V1.
2. Connect the host PC Wi-Fi to the `ESP32-CAM` SoftAP (`192.168.4.1`) and run:
```bash
python src/probar_conexion_esp32.py
python src/vigilancia_en_vivo.py --stream http://192.168.4.1:81/stream --skip-frames 5
```

### Reproduce Fair Baselines & `timeit` Micro-Benchmarks
Place the public benchmark clips (`CAVIAR` and `PETS2009 S2L1`) in your dataset directory and execute:
```bash
python benchmarks/run_fair_baselines_ieee.py
```
Pre-computed verified JSON outputs are provided in `benchmarks/fair_baselines_ieee_results.json` and `benchmarks/native_4thread_results.json`.

---

## 4. Key Experimental Results Summary

| Method (`6 sequences`, `1,800 frames`, `IoU ≥ 0.50`) | YOLO % | Median (ms) | Mean MOTA (%) | Global IDF1 (%) | Total IDSW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GMM (MOG2) + IoU` | 0.0% | 8.21 | 0.2 | 20.2 | 58 |
| `YOLOv8n (K=1, 640 px) + SORT` | 100.0% | 255.77 | **80.2** | 75.4 | 111 |
| `YOLOv8n (K=1, 640 px) + ByteTrack` | 100.0% | 258.81 | 52.6* | **77.5** | 48 |
| `YOLOv8n (K=1, 320 px) + ByteTrack` | 100.0% | 94.70 | 46.1 | 49.7 | 92 |
| `YOLOv8n (K=5, 640 px) + Kalman-Only` | 20.0% | 0.09 | 52.3 | 69.8 | 200 |
| `YOLOv8n (K=5, 640 px) + CamShift + KF` | 20.0% | 0.94 | 39.5 | 61.4 | 213 |
| `YOLOv8n (K=5, 640 px) + LK Flow + KF` | 20.0% | 4.33 | 57.0 | 71.9 | 127 |
| **`Proposed: YOLOv8n (K=5, 640 px) + GridShift + KF`** | **20.3%** | **2.28** | **62.3** | **70.1** | **46** |

*\*Evaluated against an automatic dense-YOLOv8n (`K=1`, `640 px`) Hungarian-Kalman reference on 1 CPU thread (`AMD Ryzen 7 170`, `15.3 GB RAM`). On 4 native threads, `Proposed K=5` achieves `73.7 FPS` offline headroom (`13.58 ms` mean, `4.97×` over `K=1`) on `Indoor-Corridor-02` and `53.8 FPS` on `Arequipa-CCTV`.*

---

## 5. Ethics & Privacy Notice
All processing executes locally in volatile RAM with zero biometric/facial recognition. Raw urban traffic video (`Arequipa-CCTV`) is excluded from redistribution in accordance with Peruvian Personal Data Protection Law No. 29733 (D.S. No. 016-2024-JUS).

## 6. License
Released under the [MIT License](LICENSE).
