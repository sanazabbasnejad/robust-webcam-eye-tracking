import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import sys
import subprocess
from pathlib import Path
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# Robust Eye Tracking - Version 2
# Improvements:
# 1) More stable center calibration using multiple frames
# 2) Head-movement compensation calibration using simple linear regression
# 3) Better head pose angle normalization
# 4) Blink / invalid-frame detection
# 5) CSV recording for academic analysis
# ============================================================


# -------------------- PATHS --------------------
PROJECT_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = PROJECT_DIR / "data" / "recordings"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

SCREEN_MAPPING_PATH = PROJECT_DIR / "models" / "screen_mapping_coefficients.npy"

MODEL_CANDIDATES = [
    PROJECT_DIR / "models" / "face_landmarker.task",
    PROJECT_DIR / "face_landmarker.task"
]

MODEL_PATH = None
for path in MODEL_CANDIDATES:
    if path.exists():
        MODEL_PATH = path
        break

if MODEL_PATH is None:
    print("ERROR: face_landmarker.task not found.")
    print("Put it here:")
    print(PROJECT_DIR / "models" / "face_landmarker.task")
    exit()


# -------------------- MEDIAPIPE SETUP --------------------
base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

detector = vision.FaceLandmarker.create_from_options(options)


# -------------------- LANDMARK IDS --------------------
NOSE_TIP = 1
CHIN = 152

LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263

LEFT_MOUTH = 61
RIGHT_MOUTH = 291

LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

LEFT_EYE_UPPER = 159
LEFT_EYE_LOWER = 145

RIGHT_EYE_UPPER = 386
RIGHT_EYE_LOWER = 374


# -------------------- PARAMETERS --------------------
SMOOTHING_ALPHA = 0.65

CENTER_CALIBRATION_FRAMES = 60
MIN_HEAD_CALIBRATION_SAMPLES = 80

BLINK_THRESHOLD = 0.13

MAX_VALID_DELTA_PITCH = 30.0
MAX_VALID_DELTA_YAW = 30.0
MAX_VALID_DELTA_ROLL = 25.0

SACCADE_VELOCITY_THRESHOLD = 1.20
MICROSACCADE_VELOCITY_THRESHOLD = 0.35
MICROSACCADE_MAX_AMPLITUDE = 0.035

QUALITY_SCORE_THRESHOLD = 0.65
BINOCULAR_DIFF_BAD = 0.18
FACE_SCALE_DELTA_BAD = 0.12
EYE_OPENNESS_SOFT_MARGIN = 0.06
SCALE_JUMP_IGNORE = 0.02

HEAD_COMP_APPLY_QUALITY_MIN = 0.25
HEAD_COMP_APPLY_QUALITY_FULL = 0.65
PASSIVE_TRAIN_QUALITY_MIN = 0.35

RIDGE_LAMBDA = 1e-2
AUTO_ANALYZE_ON_RECORD_STOP = True

SCREEN_CALIBRATION_FRAMES_PER_POINT = 45
SCREEN_CALIBRATION_MIN_QUALITY = 0.70
SCREEN_CALIBRATION_GRID_LEVELS = [0.15, 0.50, 0.85]
SCREEN_MAPPING_RIDGE_LAMBDA = 2e-2
SCREEN_FEATURE_DIM = 17

PASSIVE_FIXATION_MIN_FRAMES = 12
PASSIVE_MIN_TRAINING_SAMPLES = 150
PASSIVE_REFIT_MIN_NEW_SAMPLES = 120
PASSIVE_MAX_TRAINING_SAMPLES = 6000
PASSIVE_MIN_HEAD_MOTION_DEG = 0.8

# -------------------- CIRCULAR TARGET TRACKING TASK --------------------
# This task creates a moving target on the screen and measures:
# 1) spatial error between predicted gaze and target
# 2) hit rate inside the target circle
# 3) approximate timing lag while the target moves around a circle
TRACKING_TASK_RADIUS = 0.32
TRACKING_TASK_TARGET_RADIUS = 0.055
TRACKING_TASK_SPEED_DEG_PER_SEC = 45.0
# برای اینکه T بدون screen mapping هم کار کند، حداقل کیفیت را صفر گذاشتیم.
# اگر بعداً خواستی فقط فریم‌های خیلی خوب ذخیره شوند، می‌توانی 0.30 بگذاری.
TRACKING_TASK_MIN_QUALITY = 0.00

# اگر screen mapping انجام نشده باشد، تسک با یک نگاشت ساده از gaze delta اجرا می‌شود.
# این حالت برای شروع سریع و نمایش دایره کافی است؛ برای اندازه‌گیری دقیق‌تر می‌توانی بعداً M را هم انجام بدهی.
TRACKING_TASK_ALLOW_AUTO_MAPPING = True
TRACKING_TASK_AUTO_SCALE_X = 1.15
TRACKING_TASK_AUTO_SCALE_Y = 2.80

TRACKING_TASK_DIR = PROJECT_DIR / "data" / "tracking_tasks"
TRACKING_TASK_DIR.mkdir(parents=True, exist_ok=True)


# -------------------- FUNCTIONS --------------------
def draw_text(frame, text, x, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


def landmark_to_pixel(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)
    return np.array([x, y], dtype=np.float64)


def get_point(face, landmark_id, width, height):
    return landmark_to_pixel(face[landmark_id], width, height)


def mean_point(face, landmark_ids, width, height):
    points = []
    for idx in landmark_ids:
        points.append(get_point(face, idx, width, height))
    return np.mean(points, axis=0)


def sorted_eye_corners(point_a, point_b):
    """
    Sort eye corners from image-left to image-right.
    This makes horizontal gaze values more consistent between both eyes.
    """
    if point_a[0] <= point_b[0]:
        return point_a, point_b
    else:
        return point_b, point_a


def normalize_iris_position(iris_center, corner_left, corner_right):
    """
    Iris position is normalized inside the eye.
    x_norm:
        0 means close to left corner of the eye image
        1 means close to right corner of the eye image
    y_norm:
        relative vertical position inside the eye
    """
    eye_vector = corner_right - corner_left
    eye_width = np.linalg.norm(eye_vector)

    if eye_width < 1:
        return None, None

    iris_vector = iris_center - corner_left

    x_norm = np.dot(iris_vector, eye_vector) / (eye_width ** 2)

    perpendicular = np.array([-eye_vector[1], eye_vector[0]])
    perpendicular_length = np.linalg.norm(perpendicular)

    if perpendicular_length < 1:
        return None, None

    perpendicular = perpendicular / perpendicular_length
    y_norm = np.dot(iris_vector, perpendicular) / eye_width

    return float(x_norm), float(y_norm)


def normalize_pose_angle(angle):
    """
    Makes angles easier to interpret.
    For example, 175 degrees becomes about -5 degrees.
    """
    angle = ((angle + 180.0) % 360.0) - 180.0

    if angle > 90.0:
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0

    return float(angle)


def rotation_matrix_to_euler_angles(rotation_matrix):
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        yaw = np.arctan2(-rotation_matrix[2, 0], sy)
        roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    else:
        pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        yaw = np.arctan2(-rotation_matrix[2, 0], sy)
        roll = 0

    pitch = normalize_pose_angle(np.degrees(pitch))
    yaw = normalize_pose_angle(np.degrees(yaw))
    roll = normalize_pose_angle(np.degrees(roll))

    return pitch, yaw, roll


def estimate_head_pose(face, width, height):
    image_points = np.array([
        get_point(face, NOSE_TIP, width, height),
        get_point(face, CHIN, width, height),
        get_point(face, LEFT_EYE_OUTER, width, height),
        get_point(face, RIGHT_EYE_OUTER, width, height),
        get_point(face, LEFT_MOUTH, width, height),
        get_point(face, RIGHT_MOUTH, width, height)
    ], dtype=np.float64)

    model_points = np.array([
        [0.0, 0.0, 0.0],
        [0.0, -63.6, -12.5],
        [-43.3, 32.7, -26.0],
        [43.3, 32.7, -26.0],
        [-28.9, -28.9, -24.1],
        [28.9, -28.9, -24.1]
    ], dtype=np.float64)

    focal_length = width
    center = (width / 2, height / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion_coefficients = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion_coefficients,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    pitch, yaw, roll = rotation_matrix_to_euler_angles(rotation_matrix)

    return np.array([pitch, yaw, roll], dtype=np.float64)


def calculate_eye_openness(face, width, height):
    left_outer = get_point(face, LEFT_EYE_OUTER, width, height)
    left_inner = get_point(face, LEFT_EYE_INNER, width, height)
    left_upper = get_point(face, LEFT_EYE_UPPER, width, height)
    left_lower = get_point(face, LEFT_EYE_LOWER, width, height)

    right_outer = get_point(face, RIGHT_EYE_OUTER, width, height)
    right_inner = get_point(face, RIGHT_EYE_INNER, width, height)
    right_upper = get_point(face, RIGHT_EYE_UPPER, width, height)
    right_lower = get_point(face, RIGHT_EYE_LOWER, width, height)

    left_width = np.linalg.norm(left_inner - left_outer)
    right_width = np.linalg.norm(right_inner - right_outer)

    left_height = np.linalg.norm(left_upper - left_lower)
    right_height = np.linalg.norm(right_upper - right_lower)

    if left_width < 1 or right_width < 1:
        return 0.0

    left_ratio = left_height / left_width
    right_ratio = right_height / right_width

    return float((left_ratio + right_ratio) / 2.0)


def is_head_valid(head_delta):
    pitch_delta = abs(head_delta[0])
    yaw_delta = abs(head_delta[1])
    roll_delta = abs(head_delta[2])

    if pitch_delta > MAX_VALID_DELTA_PITCH:
        return False

    if yaw_delta > MAX_VALID_DELTA_YAW:
        return False

    if roll_delta > MAX_VALID_DELTA_ROLL:
        return False

    return True


def classify_eye_event(current_gaze, previous_gaze, dt):
    if current_gaze is None or previous_gaze is None or dt <= 0:
        return "unknown", 0.0, 0.0

    dx = current_gaze[0] - previous_gaze[0]
    dy = current_gaze[1] - previous_gaze[1]

    amplitude = np.sqrt(dx ** 2 + dy ** 2)
    velocity = amplitude / dt

    if velocity >= SACCADE_VELOCITY_THRESHOLD:
        label = "saccade"
    elif velocity >= MICROSACCADE_VELOCITY_THRESHOLD and amplitude <= MICROSACCADE_MAX_AMPLITUDE:
        label = "possible_microsaccade"
    else:
        label = "fixation"

    return label, float(velocity), float(amplitude)


def build_head_features(head_delta, scale_delta):
    p = float(head_delta[0])
    y = float(head_delta[1])
    r = float(head_delta[2])
    s = float(scale_delta)

    return np.array([
        p,
        y,
        r,
        s,
        p * y,
        p * s,
        y * s,
        p * p,
        y * y,
        r * r
    ], dtype=np.float64)


def build_screen_features(
    raw_gaze,
    compensated_gaze,
    head_delta,
    scale_delta,
    binocular_diff
):
    rgx = float(raw_gaze[0])
    rgy = float(raw_gaze[1])
    cgx = float(compensated_gaze[0])
    cgy = float(compensated_gaze[1])

    p = float(head_delta[0])
    y = float(head_delta[1])
    r = float(head_delta[2])
    s = float(scale_delta)
    b = float(binocular_diff)

    return np.array([
        cgx,
        cgy,
        rgx,
        rgy,
        p,
        y,
        r,
        s,
        b,
        cgx * cgx,
        cgy * cgy,
        cgx * cgy,
        p * y,
        p * s,
        y * s,
        y * y,
        p * p
    ], dtype=np.float64)


def fit_ridge_regression(X, Y, ridge_lambda):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    if X.ndim != 2 or Y.ndim != 2:
        return None

    if X.shape[0] != Y.shape[0] or X.shape[0] < 10:
        return None

    y_norm = np.linalg.norm(Y, axis=1)
    if len(y_norm) >= 20:
        cutoff = np.percentile(y_norm, 97)
        keep = y_norm <= cutoff
        X = X[keep]
        Y = Y[keep]

    if len(X) < 10:
        return None

    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    X_with_bias = np.hstack([X, ones])

    n_features = X_with_bias.shape[1]
    reg = np.eye(n_features, dtype=np.float64) * float(ridge_lambda)
    reg[-1, -1] = 0.0

    xtx = X_with_bias.T @ X_with_bias
    xty = X_with_bias.T @ Y

    try:
        coefficients = np.linalg.solve(xtx + reg, xty)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.pinv(xtx + reg) @ xty

    return coefficients.astype(np.float64)


def predict_ridge(features, coefficients):
    if coefficients is None:
        return None

    x = np.asarray(features, dtype=np.float64)
    x = np.hstack([x, np.array([1.0], dtype=np.float64)])
    y = x @ coefficients
    return y.astype(np.float64)


def compute_quality_score(
    blink_detected,
    head_is_valid,
    eye_openness,
    left_gaze,
    right_gaze,
    scale_delta,
    previous_scale_delta
):
    if blink_detected or not head_is_valid:
        return 0.0

    base = 1.0

    if left_gaze is None or right_gaze is None:
        return 0.0

    dx = float(left_gaze[0] - right_gaze[0])
    dy = float(left_gaze[1] - right_gaze[1])
    binocular_diff = float(np.sqrt(dx * dx + dy * dy))
    binocular_score = max(0.0, 1.0 - (binocular_diff / BINOCULAR_DIFF_BAD))

    openness_score = 1.0
    if eye_openness < (BLINK_THRESHOLD + EYE_OPENNESS_SOFT_MARGIN):
        openness_score = (eye_openness - BLINK_THRESHOLD) / max(EYE_OPENNESS_SOFT_MARGIN, 1e-6)
        openness_score = float(np.clip(openness_score, 0.0, 1.0))

    scale_score = 1.0
    if previous_scale_delta is not None:
        scale_jump = abs(float(scale_delta) - float(previous_scale_delta))
        scale_jump = max(0.0, scale_jump - SCALE_JUMP_IGNORE)
        scale_score = max(0.0, 1.0 - (scale_jump / FACE_SCALE_DELTA_BAD))

    quality = base * binocular_score * openness_score * scale_score
    return float(np.clip(quality, 0.0, 1.0))


def fit_head_compensation_model(head_samples, gaze_samples):
    if len(head_samples) < MIN_HEAD_CALIBRATION_SAMPLES:
        return None

    X = np.array(head_samples, dtype=np.float64)
    Y = np.array(gaze_samples, dtype=np.float64)

    if X.ndim != 2 or Y.ndim != 2:
        return None

    if X.shape[0] != Y.shape[0]:
        return None

    y_norm = np.linalg.norm(Y, axis=1)
    if len(y_norm) >= 10:
        cutoff = np.percentile(y_norm, 95)
        keep = y_norm <= cutoff
        X = X[keep]
        Y = Y[keep]

    if len(X) < MIN_HEAD_CALIBRATION_SAMPLES:
        return None

    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    X_with_bias = np.hstack([X, ones])

    n_features = X_with_bias.shape[1]
    reg = np.eye(n_features, dtype=np.float64) * RIDGE_LAMBDA
    reg[-1, -1] = 0.0

    xtx = X_with_bias.T @ X_with_bias
    xty = X_with_bias.T @ Y

    try:
        coefficients = np.linalg.solve(xtx + reg, xty)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.pinv(xtx + reg) @ xty

    return coefficients.astype(np.float64)


def predict_head_effect(head_delta, scale_delta, coefficients):
    if coefficients is None:
        return np.array([0.0, 0.0], dtype=np.float64)

    features = build_head_features(head_delta, scale_delta)
    x = np.hstack([features, np.array([1.0], dtype=np.float64)])

    predicted_effect = x @ coefficients
    return predicted_effect.astype(np.float64)


def wrap_angle_rad(angle):
    """Keep angle between -pi and +pi."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def get_circular_tracking_target(elapsed_time):
    """
    Returns the current moving target location in normalized screen coordinates.
    x and y are between 0 and 1.
    The target starts from the top and moves clockwise.
    """
    angular_speed = np.deg2rad(TRACKING_TASK_SPEED_DEG_PER_SEC)
    angle = -np.pi / 2.0 + angular_speed * float(elapsed_time)

    target_x = 0.5 + TRACKING_TASK_RADIUS * np.cos(angle)
    target_y = 0.5 + TRACKING_TASK_RADIUS * np.sin(angle)

    return float(target_x), float(target_y), float(angle), float(angular_speed)


def open_tracking_task_file():
    filename = TRACKING_TASK_DIR / f"circular_tracking_task_{int(time.time())}.csv"
    f = open(filename, mode="w", newline="", encoding="utf-8")
    writer = csv.writer(f)
    writer.writerow([
        "frame_number",
        "timestamp",
        "elapsed_time",
        "target_x",
        "target_y",
        "gaze_x",
        "gaze_y",
        "error_norm",
        "error_px",
        "angle_error_deg",
        "timing_lag_sec",
        "hit",
        "quality_score",
        "valid_frame",
        "screen_mapping_active",
        "mapping_mode",
        "event_label"
    ])
    return f, writer, filename


def summarize_tracking_task(samples):
    if len(samples) == 0:
        return "No valid samples were recorded for the tracking task."

    arr = np.array(samples, dtype=np.float64)

    mean_error_px = float(np.mean(arr[:, 0]))
    median_error_px = float(np.median(arr[:, 0]))
    hit_rate = float(np.mean(arr[:, 1]) * 100.0)
    mean_abs_lag = float(np.mean(np.abs(arr[:, 2])))

    return (
        f"samples={len(samples)} | "
        f"mean_error={mean_error_px:.1f}px | "
        f"median_error={median_error_px:.1f}px | "
        f"hit_rate={hit_rate:.1f}% | "
        f"mean_abs_lag={mean_abs_lag:.3f}s"
    )


# -------------------- CAMERA --------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    detector.close()
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# -------------------- STATE VARIABLES --------------------
frame_number = 0
last_timestamp_ms = 0

calibrated_center = False
center_calibration_active = False
center_gaze_samples = []
center_head_samples = []
center_scale_samples = []

baseline_gaze = None
baseline_head_pose = None
baseline_face_scale = None

head_calibration_active = False
head_calibration_head_samples = []
head_calibration_gaze_samples = []
head_compensation_coefficients = None
training_feature_samples = deque(maxlen=PASSIVE_MAX_TRAINING_SAMPLES)
training_gaze_samples = deque(maxlen=PASSIVE_MAX_TRAINING_SAMPLES)
new_training_samples_since_fit = 0
passive_fixation_buffer = []

screen_mapping_coefficients = None
screen_calibration_active = False
screen_calibration_index = 0
screen_calibration_features = []
screen_calibration_labels = []
screen_calibration_progress = 0
screen_calibration_targets = [(x, y) for y in SCREEN_CALIBRATION_GRID_LEVELS for x in SCREEN_CALIBRATION_GRID_LEVELS]

if SCREEN_MAPPING_PATH.exists():
    try:
        loaded = np.load(SCREEN_MAPPING_PATH)
        if loaded.shape == (SCREEN_FEATURE_DIM + 1, 2):
            screen_mapping_coefficients = loaded.astype(np.float64)
            print("Loaded screen mapping model:", SCREEN_MAPPING_PATH)
    except Exception:
        screen_mapping_coefficients = None

smoothed_raw_gaze = None
previous_compensated_gaze = None
previous_time = None
previous_scale_delta = None

recording = False
csv_file = None
csv_writer = None
recording_path = None

tracking_task_active = False
tracking_task_start_time = None
tracking_task_file = None
tracking_task_writer = None
tracking_task_path = None
tracking_task_samples = []
last_tracking_task_summary = ""


print("Robust Eye Tracking V2 Started")
print("Model path:", MODEL_PATH)
print("Keys:")
print("C = Calibrate center gaze")
print("H = Start/Stop head-movement calibration")
print("M = Calibrate screen mapping (9-point)")
print("T = Start/Stop circular target tracking task")
print("S = Start/Stop CSV recording")
print("R = Reset calibration")
print("Q or ESC = Quit")


# -------------------- MAIN LOOP --------------------
while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame.")
        break

    frame_number += 1
    current_time = time.time()

    timestamp_ms = int(current_time * 1000)
    if timestamp_ms <= last_timestamp_ms:
        timestamp_ms = last_timestamp_ms + 1
    last_timestamp_ms = timestamp_ms

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame = np.ascontiguousarray(rgb_frame)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = detector.detect_for_video(mp_image, timestamp_ms)

    raw_gaze = None
    compensated_gaze = None
    head_pose = None
    head_delta = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    event_label = "no_face"
    velocity = 0.0
    amplitude = 0.0
    eye_openness = 0.0
    blink_detected = False
    valid_frame = False
    quality_score = 0.0
    face_scale = None
    scale_delta = 0.0
    binocular_diff = 0.0
    screen_x = float("nan")
    screen_y = float("nan")
    screen_mapping_active = 0

    tracking_target_x = float("nan")
    tracking_target_y = float("nan")
    tracking_error_norm = float("nan")
    tracking_error_px = float("nan")
    tracking_angle_error_deg = float("nan")
    tracking_lag_sec = float("nan")
    tracking_hit = 0

    if result.face_landmarks:
        face = result.face_landmarks[0]

        if len(face) >= 477:
            head_pose = estimate_head_pose(face, width, height)

            left_iris_center = mean_point(face, LEFT_IRIS, width, height)
            right_iris_center = mean_point(face, RIGHT_IRIS, width, height)

            left_outer = get_point(face, LEFT_EYE_OUTER, width, height)
            left_inner = get_point(face, LEFT_EYE_INNER, width, height)

            right_outer = get_point(face, RIGHT_EYE_OUTER, width, height)
            right_inner = get_point(face, RIGHT_EYE_INNER, width, height)

            left_corner_a, left_corner_b = sorted_eye_corners(left_outer, left_inner)
            right_corner_a, right_corner_b = sorted_eye_corners(right_outer, right_inner)

            left_x, left_y = normalize_iris_position(
                left_iris_center,
                left_corner_a,
                left_corner_b
            )

            right_x, right_y = normalize_iris_position(
                right_iris_center,
                right_corner_a,
                right_corner_b
            )

            if left_x is not None and right_x is not None and left_y is not None and right_y is not None:
                dx_lr = float(left_x - right_x)
                dy_lr = float(left_y - right_y)
                binocular_diff = float(np.sqrt(dx_lr * dx_lr + dy_lr * dy_lr))

            eye_openness = calculate_eye_openness(face, width, height)
            blink_detected = eye_openness < BLINK_THRESHOLD

            if left_x is not None and right_x is not None and head_pose is not None:
                raw_gaze = np.array([
                    (left_x + right_x) / 2.0,
                    (left_y + right_y) / 2.0
                ], dtype=np.float64)

                if smoothed_raw_gaze is None:
                    smoothed_raw_gaze = raw_gaze.copy()
                else:
                    smoothed_raw_gaze = (
                        SMOOTHING_ALPHA * smoothed_raw_gaze +
                        (1.0 - SMOOTHING_ALPHA) * raw_gaze
                    )

                # Draw points
                cv2.circle(frame, tuple(left_iris_center.astype(int)), 4, (0, 0, 255), -1)
                cv2.circle(frame, tuple(right_iris_center.astype(int)), 4, (0, 0, 255), -1)

                for p in [left_corner_a, left_corner_b, right_corner_a, right_corner_b]:
                    cv2.circle(frame, tuple(p.astype(int)), 3, (255, 0, 0), -1)

                left_eye_width = float(np.linalg.norm(left_corner_b - left_corner_a))
                right_eye_width = float(np.linalg.norm(right_corner_b - right_corner_a))
                face_scale = (left_eye_width + right_eye_width) / 2.0

                # Center calibration mode
                if center_calibration_active and not blink_detected:
                    center_gaze_samples.append(raw_gaze.copy())
                    center_head_samples.append(head_pose.copy())
                    if face_scale is not None:
                        center_scale_samples.append(float(face_scale))

                    progress = len(center_gaze_samples)
                    draw_text(
                        frame,
                        f"Center calibration: {progress}/{CENTER_CALIBRATION_FRAMES}",
                        20,
                        160,
                        (0, 255, 255)
                    )

                    if progress >= CENTER_CALIBRATION_FRAMES:
                        baseline_gaze = np.median(
                            np.array(center_gaze_samples),
                            axis=0
                        )

                        baseline_head_pose = np.median(
                            np.array(center_head_samples),
                            axis=0
                        )

                        if len(center_scale_samples) > 0:
                            baseline_face_scale = float(np.median(np.array(center_scale_samples, dtype=np.float64)))
                        else:
                            baseline_face_scale = None

                        calibrated_center = True
                        center_calibration_active = False

                        previous_compensated_gaze = None
                        previous_time = None
                        previous_scale_delta = None

                        print("Center calibration completed.")
                        print("Baseline gaze:", baseline_gaze)
                        print("Baseline head pose:", baseline_head_pose)
                        print("Baseline face scale:", baseline_face_scale)

                # Normal processing after center calibration
                if calibrated_center and baseline_gaze is not None and baseline_head_pose is not None:
                    head_delta = head_pose - baseline_head_pose

                    raw_delta = smoothed_raw_gaze - baseline_gaze

                    if baseline_face_scale is not None and face_scale is not None and baseline_face_scale > 1e-6:
                        scale_delta = (float(face_scale) - float(baseline_face_scale)) / float(baseline_face_scale)
                    else:
                        scale_delta = 0.0

                    head_is_valid = is_head_valid(head_delta)
                    quality_score = compute_quality_score(
                        blink_detected,
                        head_is_valid,
                        eye_openness,
                        (left_x, left_y),
                        (right_x, right_y),
                        scale_delta,
                        previous_scale_delta
                    )
                    previous_scale_delta = scale_delta

                    if blink_detected:
                        event_label = "blink"
                        compensated_gaze = np.array([0.0, 0.0], dtype=np.float64)

                    elif not head_is_valid:
                        event_label = "invalid_head_movement"
                        compensated_gaze = raw_delta.copy()

                    else:
                        apply_weight = 0.0
                        if head_compensation_coefficients is not None and not head_calibration_active:
                            apply_weight = (quality_score - HEAD_COMP_APPLY_QUALITY_MIN) / max(
                                (HEAD_COMP_APPLY_QUALITY_FULL - HEAD_COMP_APPLY_QUALITY_MIN),
                                1e-6
                            )
                            apply_weight = float(np.clip(apply_weight, 0.0, 1.0))

                        predicted_head_effect = np.array([0.0, 0.0], dtype=np.float64)
                        if apply_weight > 0.0:
                            predicted_head_effect = predict_head_effect(
                                head_delta,
                                scale_delta,
                                head_compensation_coefficients
                            ) * apply_weight

                        compensated_gaze = raw_delta - predicted_head_effect
                        valid_frame = True

                        if screen_mapping_coefficients is not None and not screen_calibration_active:
                            if quality_score >= QUALITY_SCORE_THRESHOLD:
                                screen_features = build_screen_features(
                                    raw_gaze,
                                    compensated_gaze,
                                    head_delta,
                                    scale_delta,
                                    binocular_diff
                                )
                                pred = predict_ridge(screen_features, screen_mapping_coefficients)
                                if pred is not None:
                                    screen_x = float(np.clip(pred[0], 0.0, 1.0))
                                    screen_y = float(np.clip(pred[1], 0.0, 1.0))
                                    screen_mapping_active = 1

                        if screen_calibration_active:
                            target_x, target_y = screen_calibration_targets[screen_calibration_index]
                            tx = int(target_x * width)
                            ty = int(target_y * height)
                            cv2.circle(frame, (tx, ty), 14, (0, 255, 255), 2)
                            cv2.line(frame, (tx - 18, ty), (tx + 18, ty), (0, 255, 255), 2)
                            cv2.line(frame, (tx, ty - 18), (tx, ty + 18), (0, 255, 255), 2)

                            draw_text(
                                frame,
                                f"Screen mapping: point {screen_calibration_index + 1}/{len(screen_calibration_targets)} | {screen_calibration_progress}/{SCREEN_CALIBRATION_FRAMES_PER_POINT}",
                                20,
                                280,
                                (0, 255, 255),
                                0.55
                            )

                            if valid_frame and quality_score >= SCREEN_CALIBRATION_MIN_QUALITY:
                                features = build_screen_features(
                                    raw_gaze,
                                    compensated_gaze,
                                    head_delta,
                                    scale_delta,
                                    binocular_diff
                                )
                                screen_calibration_features.append(features)
                                screen_calibration_labels.append(np.array([target_x, target_y], dtype=np.float64))
                                screen_calibration_progress += 1

                            if screen_calibration_progress >= SCREEN_CALIBRATION_FRAMES_PER_POINT:
                                screen_calibration_index += 1
                                screen_calibration_progress = 0

                                if screen_calibration_index >= len(screen_calibration_targets):
                                    model = fit_ridge_regression(
                                        np.array(screen_calibration_features, dtype=np.float64),
                                        np.array(screen_calibration_labels, dtype=np.float64),
                                        SCREEN_MAPPING_RIDGE_LAMBDA
                                    )
                                    if model is not None and model.shape == (SCREEN_FEATURE_DIM + 1, 2):
                                        screen_mapping_coefficients = model
                                        try:
                                            SCREEN_MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
                                            np.save(SCREEN_MAPPING_PATH, screen_mapping_coefficients)
                                            print("Screen mapping model saved:", SCREEN_MAPPING_PATH)
                                        except Exception as e:
                                            print("Failed to save screen mapping model:", e)
                                        print("Screen mapping calibration completed.")
                                    else:
                                        print("Screen mapping calibration failed.")

                                    screen_calibration_active = False
                                    screen_calibration_index = 0
                                    screen_calibration_features = []
                                    screen_calibration_labels = []
                                    screen_calibration_progress = 0

                        # Head calibration mode
                        if head_calibration_active:
                            head_calibration_head_samples.append(
                                build_head_features(head_delta, scale_delta)
                            )
                            head_calibration_gaze_samples.append(raw_delta.copy())
                            event_label = "collecting_head_calibration"

                        else:
                            if previous_time is not None:
                                dt = current_time - previous_time
                                event_label, velocity, amplitude = classify_eye_event(
                                    compensated_gaze,
                                    previous_compensated_gaze,
                                    dt
                                )
                            else:
                                event_label = "unknown"

                            previous_compensated_gaze = compensated_gaze.copy()
                            previous_time = current_time

                        collect_passive = (
                            event_label == "fixation" and
                            quality_score >= PASSIVE_TRAIN_QUALITY_MIN and
                            not head_calibration_active and
                            not center_calibration_active
                        )

                        if collect_passive:
                            passive_fixation_buffer.append(
                                (head_delta.copy(), float(scale_delta), raw_delta.copy())
                            )
                        else:
                            if len(passive_fixation_buffer) >= PASSIVE_FIXATION_MIN_FRAMES:
                                head_deltas = np.array([s[0] for s in passive_fixation_buffer], dtype=np.float64)
                                scale_deltas = np.array([s[1] for s in passive_fixation_buffer], dtype=np.float64)
                                raw_deltas = np.array([s[2] for s in passive_fixation_buffer], dtype=np.float64)

                                center_raw = np.median(raw_deltas, axis=0)
                                residuals = raw_deltas - center_raw

                                motion = float(np.max(np.linalg.norm(head_deltas - np.median(head_deltas, axis=0), axis=1)))
                                scale_motion = float(np.std(scale_deltas))

                                if motion >= PASSIVE_MIN_HEAD_MOTION_DEG or scale_motion >= 0.01:
                                    for i in range(len(passive_fixation_buffer)):
                                        training_feature_samples.append(
                                            build_head_features(head_deltas[i], scale_deltas[i])
                                        )
                                        training_gaze_samples.append(residuals[i])
                                        new_training_samples_since_fit += 1

                                    if (
                                        len(training_feature_samples) >= PASSIVE_MIN_TRAINING_SAMPLES and
                                        new_training_samples_since_fit >= PASSIVE_REFIT_MIN_NEW_SAMPLES and
                                        not head_calibration_active and
                                        not center_calibration_active
                                    ):
                                        model = fit_head_compensation_model(
                                            list(training_feature_samples),
                                            list(training_gaze_samples)
                                        )
                                        if model is not None:
                                            head_compensation_coefficients = model
                                            new_training_samples_since_fit = 0

                            passive_fixation_buffer = []

                else:
                    event_label = "not_calibrated"
                    compensated_gaze = np.array([0.0, 0.0], dtype=np.float64)

                # Display info
                draw_text(
                    frame,
                    f"Raw gaze: X={raw_gaze[0]:.3f}, Y={raw_gaze[1]:.3f}",
                    20,
                    35,
                    (255, 255, 0)
                )

                draw_text(
                    frame,
                    f"Head: Pitch={head_pose[0]:.1f}, Yaw={head_pose[1]:.1f}, Roll={head_pose[2]:.1f}",
                    20,
                    65,
                    (255, 255, 0)
                )

                draw_text(
                    frame,
                    f"Eye openness: {eye_openness:.3f}",
                    20,
                    95,
                    (255, 255, 0)
                )

                if calibrated_center:
                    draw_text(
                        frame,
                        f"Head delta: P={head_delta[0]:.1f}, Y={head_delta[1]:.1f}, R={head_delta[2]:.1f}",
                        20,
                        125,
                        (0, 255, 255)
                    )

                    draw_text(
                        frame,
                        f"Comp gaze: X={compensated_gaze[0]:.3f}, Y={compensated_gaze[1]:.3f}",
                        20,
                        155,
                        (0, 255, 255)
                    )

                    draw_text(
                        frame,
                        f"Event: {event_label} | Vel={velocity:.3f}",
                        20,
                        185,
                        (0, 255, 0)
                    )

                    if head_compensation_coefficients is not None and apply_weight >= 0.5 and not head_calibration_active:
                        draw_text(
                            frame,
                            "Head compensation: ACTIVE",
                            20,
                            215,
                            (0, 255, 0)
                        )
                    else:
                        if head_compensation_coefficients is None:
                            draw_text(
                                frame,
                                "Head compensation: NOT TRAINED",
                                20,
                                215,
                                (0, 0, 255)
                            )
                        else:
                            draw_text(
                                frame,
                                "Head compensation: INACTIVE",
                                20,
                                215,
                                (0, 255, 255)
                            )

                    draw_text(
                        frame,
                        f"Quality: {quality_score:.2f}",
                        20,
                        245,
                        (255, 255, 255)
                    )

                    if screen_mapping_active == 1:
                        px = int(screen_x * width)
                        py = int(screen_y * height)
                        cv2.circle(frame, (px, py), 6, (0, 255, 0), -1)

                    # ------------------------------------------------------------
                    # Circular target tracking task
                    # ------------------------------------------------------------
                    if tracking_task_active and tracking_task_start_time is not None:
                        elapsed_task = current_time - tracking_task_start_time
                        (
                            tracking_target_x,
                            tracking_target_y,
                            target_angle,
                            target_angular_speed
                        ) = get_circular_tracking_target(elapsed_task)

                        center_px = int(0.5 * width)
                        center_py = int(0.5 * height)
                        orbit_radius_px = int(TRACKING_TASK_RADIUS * min(width, height))
                        target_px = int(tracking_target_x * width)
                        target_py = int(tracking_target_y * height)
                        target_radius_px = int(TRACKING_TASK_TARGET_RADIUS * min(width, height))

                        cv2.circle(frame, (center_px, center_py), orbit_radius_px, (80, 80, 80), 1, cv2.LINE_AA)
                        cv2.circle(frame, (target_px, target_py), target_radius_px, (0, 255, 255), 3, cv2.LINE_AA)
                        cv2.circle(frame, (target_px, target_py), 4, (0, 255, 255), -1, cv2.LINE_AA)

                        # ------------------------------------------------------------
                        # Gaze position for the task
                        # 1) اگر screen mapping با M انجام شده باشد، از screen_x/screen_y دقیق‌تر استفاده می‌کنیم.
                        # 2) اگر mapping انجام نشده باشد، با compensated gaze یک نگاشت ساده می‌سازیم
                        #    تا T مستقیم کار کند و دایره دیده شود.
                        # ------------------------------------------------------------
                        task_gaze_x = float("nan")
                        task_gaze_y = float("nan")
                        task_mapping_mode = "none"
                        task_mapping_active_code = 0

                        if screen_mapping_active == 1 and not np.isnan(screen_x) and not np.isnan(screen_y):
                            task_gaze_x = float(screen_x)
                            task_gaze_y = float(screen_y)
                            task_mapping_mode = "screen_mapping"
                            task_mapping_active_code = 1

                        elif TRACKING_TASK_ALLOW_AUTO_MAPPING and compensated_gaze is not None:
                            # compensated_gaze در مرکز تقریباً صفر است.
                            # با این تبدیل ساده، مرکز صفحه = 0.5 و حرکت چشم به اطراف به مختصات صفحه تبدیل می‌شود.
                            task_gaze_x = float(np.clip(0.5 + compensated_gaze[0] * TRACKING_TASK_AUTO_SCALE_X, 0.0, 1.0))
                            task_gaze_y = float(np.clip(0.5 + compensated_gaze[1] * TRACKING_TASK_AUTO_SCALE_Y, 0.0, 1.0))
                            task_mapping_mode = "auto_delta"
                            task_mapping_active_code = 2

                        tracking_valid = (
                            valid_frame and
                            quality_score >= TRACKING_TASK_MIN_QUALITY and
                            not np.isnan(task_gaze_x) and
                            not np.isnan(task_gaze_y)
                        )

                        if not np.isnan(task_gaze_x) and not np.isnan(task_gaze_y):
                            gaze_px = int(task_gaze_x * width)
                            gaze_py = int(task_gaze_y * height)
                            cv2.circle(frame, (gaze_px, gaze_py), 8, (255, 0, 255), -1, cv2.LINE_AA)
                            cv2.line(frame, (target_px, target_py), (gaze_px, gaze_py), (255, 0, 255), 1, cv2.LINE_AA)

                        if tracking_valid:
                            dx = float(task_gaze_x - tracking_target_x)
                            dy = float(task_gaze_y - tracking_target_y)
                            tracking_error_norm = float(np.sqrt(dx * dx + dy * dy))
                            tracking_error_px = float(np.sqrt((dx * width) ** 2 + (dy * height) ** 2))

                            gaze_angle = float(np.arctan2(task_gaze_y - 0.5, task_gaze_x - 0.5))
                            angle_error = wrap_angle_rad(gaze_angle - target_angle)
                            tracking_angle_error_deg = float(np.degrees(angle_error))
                            tracking_lag_sec = float(angle_error / max(target_angular_speed, 1e-6))
                            tracking_hit = int(tracking_error_norm <= TRACKING_TASK_TARGET_RADIUS)

                            if tracking_hit:
                                cv2.circle(frame, (target_px, target_py), target_radius_px + 5, (0, 255, 0), 2, cv2.LINE_AA)

                            tracking_task_samples.append([
                                tracking_error_px,
                                tracking_hit,
                                tracking_lag_sec
                            ])

                            if tracking_task_writer is not None:
                                tracking_task_writer.writerow([
                                    frame_number,
                                    current_time,
                                    elapsed_task,
                                    tracking_target_x,
                                    tracking_target_y,
                                    task_gaze_x,
                                    task_gaze_y,
                                    tracking_error_norm,
                                    tracking_error_px,
                                    tracking_angle_error_deg,
                                    tracking_lag_sec,
                                    tracking_hit,
                                    quality_score,
                                    int(valid_frame),
                                    task_mapping_active_code,
                                    task_mapping_mode,
                                    event_label
                                ])

                        if tracking_valid:
                            task_text = f"TASK ON | follow yellow | err={tracking_error_px:.1f}px | lag={tracking_lag_sec:.3f}s | hit={tracking_hit} | {task_mapping_mode}"
                        else:
                            task_text = f"TASK ON | follow yellow circle | waiting for valid gaze | {task_mapping_mode}"

                        draw_text(
                            frame,
                            task_text,
                            20,
                            310,
                            (0, 255, 255),
                            0.52
                        )

                        if task_mapping_mode == "auto_delta":
                            draw_text(
                                frame,
                                "AUTO MODE: M is not required. For more exact screen position, calibrate M later.",
                                20,
                                340,
                                (0, 255, 255),
                                0.50
                            )

                else:
                    draw_text(
                        frame,
                        "Look at screen center and press C",
                        20,
                        125,
                        (0, 0, 255)
                    )

                if head_calibration_active:
                    draw_text(
                        frame,
                        f"HEAD CALIBRATION: keep looking CENTER, move head slowly | Samples={len(head_calibration_head_samples)}",
                        20,
                        250,
                        (0, 0, 255),
                        0.55
                    )

                if recording:
                    draw_text(frame, "RECORDING", 20, 280, (0, 0, 255))

                # CSV recording
                if recording and csv_writer is not None:
                    head_compensation_active = int(
                        head_compensation_coefficients is not None and
                        valid_frame and
                        apply_weight > 0.0 and
                        not head_calibration_active
                    )
                    csv_writer.writerow([
                        frame_number,
                        current_time,
                        raw_gaze[0],
                        raw_gaze[1],
                        compensated_gaze[0],
                        compensated_gaze[1],
                        left_x,
                        left_y,
                        right_x,
                        right_y,
                        head_pose[0],
                        head_pose[1],
                        head_pose[2],
                        head_delta[0],
                        head_delta[1],
                        head_delta[2],
                        eye_openness,
                        int(blink_detected),
                        int(valid_frame),
                        velocity,
                        amplitude,
                        event_label,
                        head_compensation_active,
                        quality_score,
                        screen_x,
                        screen_y,
                        screen_mapping_active,
                        int(tracking_task_active),
                        tracking_target_x,
                        tracking_target_y,
                        tracking_error_norm,
                        tracking_error_px,
                        tracking_angle_error_deg,
                        tracking_lag_sec,
                        tracking_hit
                    ])

        else:
            draw_text(frame, "Not enough landmarks for iris detection", 20, 40, (0, 0, 255))

    else:
        draw_text(frame, "No face detected", 20, 40, (0, 0, 255))

    draw_text(frame, "Keys: C=center | T=circle task | S=record/reports | M=optional screen map | H=head | R=reset | Q=quit",
              20, height - 25, (255, 255, 255), 0.55)

    cv2.imshow("Robust Eye Tracking V2", frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == 27 or key == ord("q"):
        break

    # Center calibration
    elif key == ord("c"):
        center_calibration_active = True
        calibrated_center = False
        center_gaze_samples = []
        center_head_samples = []
        center_scale_samples = []
        baseline_gaze = None
        baseline_head_pose = None
        baseline_face_scale = None
        previous_compensated_gaze = None
        previous_time = None
        previous_scale_delta = None
        passive_fixation_buffer = []
        screen_calibration_active = False
        screen_calibration_index = 0
        screen_calibration_features = []
        screen_calibration_labels = []
        screen_calibration_progress = 0
        screen_mapping_coefficients = None
        print("Center calibration started. Look at screen center and keep your head still.")

    # Head movement calibration
    elif key == ord("h"):
        if not calibrated_center:
            print("First press C and complete center calibration.")
        else:
            if not head_calibration_active:
                head_calibration_active = True
                head_calibration_head_samples = []
                head_calibration_gaze_samples = []
                previous_compensated_gaze = None
                previous_time = None
                print("Head calibration started.")
                print("Keep looking at the CENTER of the screen and slowly move your head left/right/up/down.")
                print("Press H again to stop and train the compensation model.")
            else:
                head_calibration_active = False
                for x, y in zip(head_calibration_head_samples, head_calibration_gaze_samples):
                    training_feature_samples.append(x)
                    training_gaze_samples.append(y)

                model = fit_head_compensation_model(
                    list(training_feature_samples),
                    list(training_gaze_samples)
                )

                if model is None:
                    print("Head calibration failed: not enough samples.")
                    print(f"Samples: {len(head_calibration_head_samples)}")
                else:
                    head_compensation_coefficients = model
                    new_training_samples_since_fit = 0
                    print("Head compensation model trained successfully.")
                    print("Coefficients:")
                    print(head_compensation_coefficients)

                previous_compensated_gaze = None
                previous_time = None

    # Screen mapping calibration
    elif key == ord("m"):
        if not calibrated_center:
            print("First press C and complete center calibration.")
        else:
            if not screen_calibration_active:
                screen_calibration_active = True
                screen_calibration_index = 0
                screen_calibration_features = []
                screen_calibration_labels = []
                screen_calibration_progress = 0
                previous_compensated_gaze = None
                previous_time = None
                print("Screen mapping calibration started.")
                print("Follow the yellow target points with your gaze. Hold steady at each point.")
                print("Press M again to cancel.")
            else:
                screen_calibration_active = False
                screen_calibration_index = 0
                screen_calibration_features = []
                screen_calibration_labels = []
                screen_calibration_progress = 0
                print("Screen mapping calibration canceled.")

    # Start / stop circular target tracking task
    elif key == ord("t") or key == ord("T"):
        if not calibrated_center:
            print("First press C and complete center calibration.")
        else:
            if not tracking_task_active:
                tracking_task_active = True
                tracking_task_start_time = time.time()
                tracking_task_samples = []
                last_tracking_task_summary = ""
                tracking_task_file, tracking_task_writer, tracking_task_path = open_tracking_task_file()
                previous_compensated_gaze = None
                previous_time = None
                print("Circular tracking task started.")
                print("Follow the yellow moving circle with your eyes. Press T again to stop.")
                if screen_mapping_coefficients is None:
                    print("Screen mapping is not calibrated. Task will use AUTO DELTA mode. Press M later only if you need more exact screen mapping.")
                else:
                    print("Screen mapping found. Task will use calibrated screen mapping when quality is good.")
                print("Task CSV:", tracking_task_path)
            else:
                tracking_task_active = False
                last_tracking_task_summary = summarize_tracking_task(tracking_task_samples)

                if tracking_task_file is not None:
                    tracking_task_file.close()
                    tracking_task_file = None
                    tracking_task_writer = None

                print("Circular tracking task stopped.")
                print("Tracking task summary:", last_tracking_task_summary)
                if tracking_task_path is not None:
                    print("Task CSV saved to:", tracking_task_path)

    # Start / stop recording
    elif key == ord("s"):
        if not recording:
            filename = RECORDINGS_DIR / f"eye_tracking_recording_{int(time.time())}.csv"

            csv_file = open(filename, mode="w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            recording_path = filename

            csv_writer.writerow([
                "frame_number",
                "timestamp",
                "raw_gaze_x",
                "raw_gaze_y",
                "compensated_gaze_x",
                "compensated_gaze_y",
                "left_gaze_x",
                "left_gaze_y",
                "right_gaze_x",
                "right_gaze_y",
                "head_pitch",
                "head_yaw",
                "head_roll",
                "head_delta_pitch",
                "head_delta_yaw",
                "head_delta_roll",
                "eye_openness",
                "blink_detected",
                "valid_frame",
                "velocity",
                "amplitude",
                "event_label",
                "head_compensation_active",
                "quality_score",
                "screen_x",
                "screen_y",
                "screen_mapping_active",
                "tracking_task_active",
                "tracking_target_x",
                "tracking_target_y",
                "tracking_error_norm",
                "tracking_error_px",
                "tracking_angle_error_deg",
                "tracking_lag_sec",
                "tracking_hit"
            ])

            recording = True
            print("Recording started:", filename)

        else:
            recording = False
            finished_path = recording_path

            if csv_file is not None:
                csv_file.close()
                csv_file = None
                csv_writer = None
                recording_path = None

            print("Recording stopped.")

            if AUTO_ANALYZE_ON_RECORD_STOP and finished_path is not None:
                analysis_script = PROJECT_DIR / "analyze_recording.py"
                if analysis_script.exists():
                    try:
                        subprocess.Popen(
                            [sys.executable, str(analysis_script), str(finished_path)],
                            cwd=str(PROJECT_DIR)
                        )
                        print("Analysis started for:", finished_path)
                    except Exception as e:
                        print("Analysis failed to start:", e)

    # Reset calibration
    elif key == ord("r"):
        calibrated_center = False
        center_calibration_active = False
        center_gaze_samples = []
        center_head_samples = []
        center_scale_samples = []
        baseline_gaze = None
        baseline_head_pose = None
        baseline_face_scale = None

        head_calibration_active = False
        head_calibration_head_samples = []
        head_calibration_gaze_samples = []
        head_compensation_coefficients = None
        training_feature_samples = deque(maxlen=PASSIVE_MAX_TRAINING_SAMPLES)
        training_gaze_samples = deque(maxlen=PASSIVE_MAX_TRAINING_SAMPLES)
        new_training_samples_since_fit = 0
        passive_fixation_buffer = []

        tracking_task_active = False
        tracking_task_start_time = None
        tracking_task_samples = []
        last_tracking_task_summary = ""
        if tracking_task_file is not None:
            tracking_task_file.close()
            tracking_task_file = None
            tracking_task_writer = None
            tracking_task_path = None

        screen_calibration_active = False
        screen_calibration_index = 0
        screen_calibration_features = []
        screen_calibration_labels = []
        screen_calibration_progress = 0
        screen_mapping_coefficients = None

        smoothed_raw_gaze = None
        previous_compensated_gaze = None
        previous_time = None
        previous_scale_delta = None

        print("Calibration reset.")


# -------------------- CLEANUP --------------------
if csv_file is not None:
    csv_file.close()

if tracking_task_file is not None:
    tracking_task_file.close()

cap.release()
cv2.destroyAllWindows()
detector.close()
