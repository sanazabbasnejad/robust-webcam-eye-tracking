# Robust Webcam Eye Tracking

A computer-vision-based eye-tracking research prototype designed to investigate more robust gaze estimation under eyeglass-related visual artifacts and head movement using a standard webcam.

The project combines facial and iris landmark tracking, personalized calibration, machine-learning-based gaze direction classification, eye-region enhancement, and experimental head-motion compensation.

---

## Overview

Webcam-based eye tracking can be affected by several practical challenges, including:

- eyeglass reflections,
- partial occlusion of the eye or pupil,
- eyeglass-induced visual distortion,
- small involuntary head movements,
- variations in eye openness,
- unstable landmark detection,
- and differences between individual users.

This project explores a low-cost approach for improving gaze estimation robustness without requiring dedicated infrared eye-tracking hardware.

The current implementation contains two complementary experimental pipelines:

1. **Machine-learning gaze direction classification**
2. **Continuous gaze estimation with head-movement compensation**

---

## Research Objectives

The project investigates methods for:

- detecting gaze direction from an ordinary webcam,
- improving robustness in users wearing eyeglasses,
- reducing instability caused by small head movements,
- performing user-specific center calibration,
- extracting normalized iris and eyelid features,
- evaluating gaze predictions using controlled visual targets,
- and generating quantitative outputs for further research analysis.

---

## System Architecture

The overall processing pipeline is:

**Webcam Input**

↓

**Face and Eye Detection**

↓

**MediaPipe Facial / Iris Landmarks**

↓

**Eye Region Extraction**

↓

**Image Enhancement**

↓

**Normalized Eye Feature Extraction**

↓

**User-Specific Calibration**

↓

**Gaze Estimation**

↓

**Temporal Stabilization**

↓

**Gaze Direction / Tracking Output**

↓

**Experimental Evaluation and Data Recording**

---

## Main Components

### 1. Facial and Iris Landmark Detection

MediaPipe is used for real-time facial landmark and iris localization.

The system extracts information from:

- left and right iris landmarks,
- eye corners,
- upper and lower eyelids,
- facial geometry,
- eye openness,
- and relative iris position.

These measurements are normalized to reduce sensitivity to image size and camera distance.

---

### 2. Eye Region Enhancement

The eye regions can be enlarged and enhanced before visualization using:

- bilateral filtering,
- ESPCN ×4 super-resolution,
- CLAHE contrast enhancement,
- unsharp masking,
- and high-quality interpolation.

The purpose of this stage is to improve the visibility of eye and iris structures in low-resolution webcam images.

The super-resolution model used in the current prototype is:

`ESPCN_x4.pb`

---

### 3. Eyeglass Detection

The project includes a trained TensorFlow/Keras model:

`glasses_cnn_best.keras`

This model is used to identify the presence of eyeglasses from the detected facial region.

Eyeglass detection is included as part of the experimental pipeline investigating gaze estimation under eyeglass-related visual artifacts.

---

## Gaze Direction Classification

The primary gaze-classification pipeline predicts five gaze classes:

| Class | Description |
|---|---|
| `center` | Looking toward the center |
| `left` | Looking left |
| `right` | Looking right |
| `up` | Looking upward |
| `down` | Looking downward |

The current gaze classifier is based on a **Random Forest** model.

Model configuration stored in the project metadata includes:

- 500 estimators
- maximum tree depth of 12
- balanced class weighting
- stable-sample filtering
- class balancing during model development

The trained classifier is stored as:

`gaze_direction_model.pkl`

and the corresponding label encoder is stored as:

`label_encoder.pkl`

---

## Eye Features

The gaze classifier uses normalized binocular eye features including:

- relative horizontal iris position,
- relative vertical iris position,
- mean iris position,
- eyelid-relative iris position,
- eye openness,
- left/right eye differences,
- and changes relative to the calibrated center position.

Examples include:

- `left_rel_x`
- `left_rel_y`
- `right_rel_x`
- `right_rel_y`
- `mean_x`
- `mean_y`
- `mean_lid_y`
- `mean_eye_open`
- `delta_mean_x`
- `delta_mean_y`
- `delta_lid_y`
- `delta_eye_open`

Additional eye-specific delta features are also used by the trained model.

---

## Personalized Center Calibration

Before gaze classification, the user looks toward the center of the screen and starts calibration.

The system collects stable eye measurements and creates an individualized baseline.

Current eye measurements are then evaluated relative to this baseline.

This approach helps reduce variation associated with:

- individual eye geometry,
- camera position,
- seating position,
- and neutral gaze characteristics.

Press:

`C`

to perform center calibration.

---

## Stability Filtering

Gaze estimation is performed using a short history of eye features.

The system evaluates temporal variation in:

- relative iris position,
- eyelid position,
- and eye openness.

Unstable observations can therefore be separated from more reliable samples before calibration or gaze estimation.

Temporal smoothing is also applied to reduce visible jitter in:

- pupil position,
- bounding boxes,
- extracted features,
- and gaze predictions.

---

## Direction-Specific Decision Logic

In addition to the machine-learning classifier, the prototype contains experimental decision rules for improving transitions between gaze states.

These include:

- center-state protection,
- horizontal evidence detection,
- upward-gaze evidence,
- downward-gaze evidence,
- confidence-based switching,
- and short-term prediction voting.

The objective is to reduce unstable switching between neighboring gaze classes while maintaining responsive gaze-direction changes.

---

## Moving-Target Evaluation

The gaze-classification application includes a full-screen target test.

After center calibration, press:

`T`

to start the evaluation.

Targets are presented at different screen locations corresponding to:

- center,
- left,
- right,
- up,
- and down.

Predictions collected during each target presentation are combined using majority voting.

This allows gaze-direction performance to be evaluated per target rather than treating every webcam frame as an independent trial.

---

## Experimental Head-Movement Compensation

A second experimental implementation is included in:

`robust_eye_tracking_v2.py`

This module investigates continuous gaze estimation while compensating for changes in head orientation.

Head pose is represented using:

- pitch,
- yaw,
- roll,
- and face-scale variation.

A calibration model estimates the relationship between head movement and apparent gaze displacement.

The estimated head-related component can then be removed from the measured gaze signal.

---

## Head Calibration

In the experimental head-compensation pipeline:

1. Center calibration is performed.
2. The participant continues looking toward the center.
3. The participant slowly moves the head:
   - left,
   - right,
   - up,
   - and down.
4. Head-motion and gaze samples are collected.
5. A regularized regression model is fitted.

Controls:

`C` — Center calibration

`H` — Start / stop head-movement calibration

---

## Screen Mapping

The experimental continuous tracking module also supports a **9-point screen calibration**.

Calibration targets are distributed across three horizontal and three vertical screen positions.

Press:

`M`

to start screen mapping.

The resulting model maps extracted gaze and head-related features to normalized screen coordinates.

This functionality is experimental and is intended for research evaluation rather than clinical-grade gaze localization.

---

## Circular Tracking Task

A circular visual target task is included for evaluating continuous gaze tracking.

The moving target is used to estimate:

- spatial gaze error,
- target hit rate,
- tracking behavior,
- and approximate temporal lag.

The generated tracking records can contain:

- target coordinates,
- predicted gaze coordinates,
- normalized error,
- pixel error,
- angular position error,
- timing lag,
- hit status,
- quality score,
- and eye-event information.

---

## Eye-Event Analysis

The experimental tracking pipeline also estimates basic eye-event behavior based on changes in gaze position.

Current event categories include:

- fixation,
- possible microsaccade,
- saccade,
- and invalid / unavailable observations.

These labels are intended as experimental signal-processing outputs and should not be interpreted as clinically validated eye-movement classifications.

---

## Frame Quality Assessment

The continuous tracking implementation calculates a frame-level quality score using factors such as:

- blink detection,
- head-pose validity,
- binocular gaze consistency,
- eye openness,
- and sudden changes in apparent face scale.

Low-quality observations can therefore be identified before they influence calibration or analysis.

---

## Output and Analysis

The system can generate research-oriented outputs including:

- gaze-point logs,
- gaze maps,
- gaze heatmaps,
- gaze-direction distributions,
- scatter plots,
- temporal gaze plots,
- confusion matrices,
- tracking reports,
- and CSV recordings.

Generated experimental data should be stored locally and should not be committed to the public repository.

---

## Repository Structure

```text
robust-webcam-eye-tracking/
│
├── gaze_app.py
├── robust_eye_tracking_v2.py
├── requirements.txt
├── .gitignore
│
├── models/
│   ├── glasses_cnn_best.keras
│   ├── gaze_direction_model.pkl
│   ├── label_encoder.pkl
│   ├── gaze_model_metadata.json
│   ├── ESPCN_x4.pb
│   └── README.md
│
└── README.md
