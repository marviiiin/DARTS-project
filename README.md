# DARTS — Drone-based Automatic Real-Time Traffic Surveillance

A deep learning system for detecting traffic incidents from thermal drone video using vehicle trajectory analysis. The system processes thermal infrared footage captured by drones over Florida highway corridors (I-75, I-275, I-4) and classifies traffic conditions into three categories:

- **Class 0** — Normal traffic flow
- **Class 1** — Congestion
- **Class 2** — Incident (crash, stalled vehicle, etc.)

## Architecture Overview

```
Thermal Drone Video
        |
        v
  [YOLOv4 Detection] ──> Vehicle bounding boxes per frame
        |
        v
  [Lucas-Kanade Optical Flow] ──> Vehicle trajectories tracked across frames
        |
        v
  [Trajectory Image Generation] ──> Grayscale/RGB trajectory plots (56x56 px)
        |
        v
  [CNN / ResNet-34 Classification] ──> Per-second incident prediction (0/1/2)
        |
        v
  [Threshold-based Aggregation] ──> Video-level incident classification
```

## Pipeline Steps

### Step 1 — Vehicle Detection (`step_1_darknet_process_250311.py`)
Runs a custom-trained **YOLOv4** model (thermal imagery) via `darknet.exe` on each drone video. Extracts high-confidence (100%) vehicle bounding box coordinates and outputs formatted CSV files with columns: `frame, x, y, width, height`.

### Step 2 — Trajectory & Dataset Generation (`step_2_baili_dataset_generate_3s_20250312.py`)
- Reads formatted bounding boxes and the original video
- Tracks vehicles across frames using **Lucas-Kanade Optical Flow**
- Compensates for drone background motion using per-video pixel speed offsets
- Generates trajectory plot images at 1-second sliding window intervals
- Labels each image (0=normal, 1=congestion, 2=incident) based on annotated time periods
- Produces datasets at multiple trajectory durations: **3s, 5s, 10s, 15s, 20s**
- Runs in parallel with 5 processes (one per trajectory length)

### Step 4.1 — CNN Training (`step_4_1_bailiCNN_3s_250303.py`)
Custom 4-layer CNN architecture:
- Conv layers: Conv(3->32) -> Conv(32->64) -> Conv(64->64) with AvgPool + ReLU
- FC layers: 64x7x7 -> 1024 -> 512 -> 128 -> 3 (with BatchNorm + Dropout)
- 60/20/20 stratified train/val/test split
- Adam optimizer (lr=0.0001) with ReduceLROnPlateau scheduler
- Early stopping (patience=20 epochs)
- Exports best model as TorchScript `.pth`
- Evaluates: Accuracy, Precision, Recall, F1-score, AUC-ROC

### Step 4.2 — ResNet Training (`step_4_2_bailiResNet_3s_250303.py`)
Same training pipeline using **ResNet-34** (trained from scratch, no pretrained weights) with the final FC layer modified for 3-class output.

### Step 4.3 — Vision Transformer (experimental)
ViT-based classification variants at 56px and 224px resolutions:
- `step_4_3_ViTransformer_56px_0313.py`
- `step_4_3_ViTransformer_224px_0313.py`

### Step 5.1 — Video-level Prediction (`step_5_1_bailiCalcuRes_videos_3s_250303.py`)
Loads the trained CNN model and runs inference on grayscale trajectory images for each video. Outputs per-second predictions alongside ground truth to CSV.

### Step 5.2 — Threshold Tuning (`step_5_2_bailiThreshold_3s_250304.py`)
Two-tier threshold system for video-level classification:
1. **Detection threshold**: What ratio of frames must be predicted as non-normal (class 1 or 2)?
2. **Incident threshold**: Of the non-normal frames, what ratio must be class 2 (incident)?

Grid searches all threshold combinations (0.1–0.9) to find optimal accuracy.

### Step 6 — Experimental Validation
- `step_6_1_exp_darknet_process_250311.py` — Darknet processing for experiment videos
- `step_6_2_baili_exp_dataset_generate_20250311.py` — Dataset generation for experiments
- `step_6_3_bailiCalcuExpRes_3s_250311.py` — Compute experimental results

### End-to-End Automatic Processing (`bailiAutomaticProcessing.py`)
Real-time pipeline that watches a folder for new videos and automatically runs:
darknet detection -> trajectory generation -> CNN inference. Logs processing time per stage.

## Project Structure

```
Drone_project/
├── README.md
├── .gitignore
│
├── step_1_*.py                    # YOLOv4 vehicle detection
├── step_2_*.py                    # Trajectory & dataset generation
├── step_4_1_*.py                  # CNN model training (+ CBAM, refined variants)
├── step_4_2_*.py                  # ResNet-34 training
├── step_4_3_*.py                  # Vision Transformer training
├── step_4_4_*.py                  # Dataset size counting
├── step_5_1_*.py                  # Video-level prediction
├── step_5_2_*.py                  # Threshold tuning
├── step_6_*.py                    # Experimental validation
│
├── bailiAutomaticProcessing.py    # End-to-end real-time pipeline
├── bailiProcessOneVideoFull.py    # Single video full processing
├── YoutubeStreamingCapturing.py   # YouTube stream capture utility
│
├── flaskAPP/                      # Flask web application
├── pyqt5/                         # PyQt5 desktop GUI
├── metrics_calculation/           # Accuracy calculation scripts
├── outdated_py_files/             # Archived earlier script versions
│
├── baili/                         # Notebooks and experiments
└── bailiRes/                      # (gitignored) Generated datasets, models, results
    ├── wholeDataset3s/
    ├── wholeDataset3s_new/
    ├── wholeDataset3s_new_56px_fixy/
    └── wholeDataset3s_new_56px_framerate_fixy/
```

## Dataset

- **Source**: Thermal infrared drone videos from I-75, I-275, and I-4 corridors in Tampa/Hillsborough County, FL
- **Camera**: Dual left/right angles at 200ft altitude, 640x512 resolution, 25-30 FPS
- **Videos**: ~50+ clips covering incidents, congestion, and normal traffic conditions
- **Generated images**: Grayscale trajectory plots organized as `dataset3s/gray/trajLen_X/{0,1,2}/`

## Dependencies

- Python 3.x
- PyTorch (with CUDA support recommended)
- OpenCV (`cv2`)
- scikit-learn
- pandas, numpy, matplotlib
- Pillow (PIL)
- YOLOv4 / Darknet (for Step 1)

## Original Repository

Forked from [mehdimonemi/Drone_project](https://github.com/mehdimonemi/Drone_project) (Branch: BaiLi) — Dr. Bai Li's work on drone-based traffic incident detection.

## License

See original repository for license terms.
