import os
import json
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import mediapipe as mp
import time
import random
import joblib
from collections import deque, Counter

# ============================================================
# Optional plotting backend for saved charts
# ============================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception as e:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    print("[WARNING] Matplotlib is not available. Chart images will not be saved:", e)


# ============================================================
# مسیر پروژه
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

GLASSES_MODEL_PATH = os.path.join(MODELS_DIR, "glasses_cnn_best.keras")
SR_MODEL_PATH = os.path.join(MODELS_DIR, "ESPCN_x4.pb")

GAZE_MODEL_PATH = os.path.join(MODELS_DIR, "gaze_direction_model.pkl")
GAZE_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
GAZE_META_PATH = os.path.join(MODELS_DIR, "gaze_model_metadata.json")

IMG_SIZE = (160, 160)


# ============================================================
# تنظیمات اصلی
# ============================================================
REQUIRE_GLASSES_FOR_GAZE = False  # برای تست نمودارها، تشخیص نگاه دیگر به تشخیص عینک وابسته نیست

FEATURE_EYE_PAD = 0.30
DISPLAY_EYE_PAD = 0.90

GLASSES_PRED_INTERVAL = 0.50
GLASSES_THRESHOLD = 0.50

SHOW_EYE_WINDOWS = True
USE_SUPER_RESOLUTION = True


# ============================================================
# کیفیت رسم همان کادرهای موجود
# ============================================================
# فقط ظاهر همان ۳ کادر را بهتر می‌کند:
# ۱. کادر صورت
# ۲. کادر چشم چپ
# ۳. کادر چشم راست
# کادر جدید اضافه نمی‌شود و کادری هم حذف نمی‌شود.

FACE_BOX_COLOR = (0, 255, 0)
EYE_BOX_COLOR = (255, 0, 0)

FACE_BOX_THICKNESS = 3
EYE_BOX_THICKNESS = 3

PUPIL_COLOR = (0, 0, 255)
IRIS_RING_COLOR = (0, 255, 255)

PUPIL_RADIUS = 3
IRIS_RING_THICKNESS = 1


# ============================================================
# تنظیمات پایداری
# ============================================================
STABLE_WINDOW = 10

STABILITY_REL_STD_LIMIT = 0.012
STABILITY_LID_STD_LIMIT = 0.035
STABILITY_OPEN_STD_LIMIT = 0.015

BOX_SMOOTHING = 0.72

# عدد کمتر یعنی دایره مردمک سریع‌تر دنبال چشم می‌آید.
# اگر مردمک کند بود، 0.25 بگذار.
# اگر مردمک لرزید، 0.45 بگذار.
PUPIL_SMOOTHING = 0.15

# این یکی برای نرم کردن ویژگی‌های ورودی مدل است، نه خود دایره مردمک.
FEATURE_SMOOTHING = 0.15

GLASSES_SMOOTHING = 0.75

CALIBRATION_SECONDS = 2.50
CALIBRATION_MIN_SAMPLES = 8


# ============================================================
# تنظیمات مدل نگاه
# ============================================================
# نسخه بهبود یافته:
# 1) خروجی سریع‌تر تغییر جهت بدهد
# 2) تشخیص مرکز با قانون کمکی اصلاح شود
GAZE_CONF_THRESHOLD = 0.32
GAZE_HISTORY_LEN = 3
GAZE_MIN_VOTES_TO_CHANGE = 1

# کاهش تأخیر تغییر جهت:
# اگر دو فریم پشت سر هم یک جهت جدید دیده شود، تاریخچه رأی‌ها پاک می‌شود
# تا رأی‌های قدیمی جهت قبلی باعث کندی تغییر خروجی نشوند.
FAST_SWITCH_ENABLED = True
FAST_SWITCH_CONF_THRESHOLD = 0.35
FAST_SWITCH_REPEAT = 1

CENTER_OVERRIDE_ENABLED = True

# اگر چشم نسبت به مرکز کالیبره‌شده تغییر کمی داشته باشد،
# حتی اگر مدل خام اشتباه کند، خروجی به center اصلاح می‌شود.
# نسخه سخت‌گیرتر:
# مرکز نباید نگاه‌های کمی بالا/پایین را بخورد.
# بنابراین محدوده center کوچک‌تر شده و شواهد جهت‌دار می‌توانند center را بلاک کنند.
CENTER_DELTA_MEAN_X_THRESHOLD = 0.035
CENTER_DELTA_MEAN_Y_THRESHOLD = 0.024
CENTER_DELTA_LID_Y_THRESHOLD = 0.040
CENTER_DELTA_EYE_OPEN_THRESHOLD = 0.040
CENTER_DELTA_SINGLE_EYE_X_THRESHOLD = 0.050
CENTER_DELTA_SINGLE_EYE_Y_THRESHOLD = 0.032
CENTER_MIN_EVIDENCE = 6
CENTER_RULE_CONFIDENCE = 0.78

# محافظ مرکز برای حالت Live:
# اگر مدل خام به اشتباه up/down/left/right گفت، اما شواهد واقعیِ جهت ضعیف بود
# و ویژگی‌های چشم هنوز نزدیک مرکز کالیبره‌شده بودند، خروجی به center برمی‌گردد.
# این بخش فقط وقتی فعال می‌شود که evidence جهت‌دار ضعیف باشد، پس نگاه واقعی بالا/پایین/چپ/راست را نمی‌خورد.
CENTER_LIVE_GUARD_ENABLED = True
CENTER_LIVE_GUARD_CONFIDENCE = 0.72
CENTER_LIVE_GUARD_DELTA_MEAN_X_THRESHOLD = 0.085
CENTER_LIVE_GUARD_DELTA_MEAN_Y_THRESHOLD = 0.085
CENTER_LIVE_GUARD_DELTA_LID_Y_THRESHOLD = 0.100
CENTER_LIVE_GUARD_DELTA_EYE_OPEN_THRESHOLD = 0.100
CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_X_THRESHOLD = 0.110
CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_Y_THRESHOLD = 0.100
CENTER_LIVE_GUARD_MIN_EVIDENCE = 5

CENTER_LIVE_GUARD_MAX_UP_EVIDENCE = 1
CENTER_LIVE_GUARD_MAX_DOWN_EVIDENCE = 1
CENTER_LIVE_GUARD_MAX_HORIZONTAL_EVIDENCE = 1
CENTER_LIVE_GUARD_ENABLE_HORIZONTAL = True  # فقط برای اصلاح left/right ضعیف و بدون evidence افقی فعال است

# اگر مدل با confidence مناسب چپ/راست را تشخیص داد،
# هیچ قانون center نباید آن را به center تبدیل کند.
STRONG_HORIZONTAL_MODEL_CONF_THRESHOLD = 0.40

# evidence جداگانه برای چپ/راست:
# با این اعداد، نگاه واقعی چپ/راست زودتر از مرکز جدا می‌شود،
# ولی center فقط وقتی left/right ضعیف و بدون شواهد افقی باشد آن را اصلاح می‌کند.
HORIZONTAL_EVIDENCE_MEAN_X_THRESHOLD = 0.022
HORIZONTAL_EVIDENCE_SINGLE_X_THRESHOLD = 0.032

CENTER_LIVE_GUARD_HARD_BLOCK_MEAN_X = 0.170
CENTER_LIVE_GUARD_HARD_BLOCK_MEAN_Y = 0.150
CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_X = 0.190
CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_Y = 0.170

# اگر نشانه‌های واضح بالا/پایین یا چپ/راست وجود داشته باشد،
# حتی اگر بعضی ویژگی‌ها نزدیک مرکز باشند، center override فعال نمی‌شود.
CENTER_BLOCK_UP_EVIDENCE = 2
CENTER_BLOCK_DOWN_EVIDENCE = 2
CENTER_BLOCK_VERTICAL_DELTA_Y = 0.024
CENTER_BLOCK_HORIZONTAL_DELTA_X = 0.028

# تست توپ فعال است تا بعد از اصلاح center و کاهش تأخیر، دقت مدل دوباره ارزیابی شود.
# ابتدا با C کالیبره کن، سپس با T تست توپ را شروع کن.
ENABLE_TRACKING_TEST = True


# ============================================================
# تنظیمات تست توپ متحرک و نقشه نگاه
# ============================================================
# دکمه T: شروع تست توپ متحرک
# دکمه M: پاک کردن نقشه نگاه
# دکمه S: ذخیره خروجی‌ها
# دکمه Q: خروج و ذخیره خودکار خروجی‌ها

OUTPUT_DIR = os.path.join(BASE_DIR, "gaze_outputs")

GAZE_LOG_CSV_PATH = os.path.join(OUTPUT_DIR, "gaze_points_log.csv")
GAZE_MAP_IMAGE_PATH = os.path.join(OUTPUT_DIR, "gaze_points_map.png")
GAZE_HEATMAP_IMAGE_PATH = os.path.join(OUTPUT_DIR, "gaze_heatmap.png")
TRACKING_REPORT_PATH = os.path.join(OUTPUT_DIR, "tracking_test_report.txt")

# نمودارهای خروجی نگاه و ارزیابی مدل
GAZE_BAR_CHART_PATH = os.path.join(OUTPUT_DIR, "gaze_direction_bar_chart.png")
GAZE_SCATTER_PLOT_PATH = os.path.join(OUTPUT_DIR, "gaze_scatter_plot.png")
GAZE_TIMELINE_PLOT_PATH = os.path.join(OUTPUT_DIR, "gaze_timeline_plot.png")
TRACKING_CONFUSION_MATRIX_PATH = os.path.join(OUTPUT_DIR, "tracking_confusion_matrix.png")

SAVE_ANALYSIS_CHARTS = True

GAZE_RECORD_INTERVAL = 0.08
GAZE_POINT_CONF_THRESHOLD = 0.25
GAZE_MAP_WIDTH = 760
GAZE_MAP_HEIGHT = 420
GAZE_POINT_RADIUS = 3
LIVE_GAZE_POINT_RADIUS = 10

# فعلاً نمایش زنده مختصات/نقطه نگاه را کنار می‌گذاریم.
# محاسبه و ذخیره داخلی می‌تواند ادامه داشته باشد، اما پنجره نقشه و نقطه روی فریم نمایش داده نمی‌شود.
SHOW_LIVE_GAZE_POINT_ON_FRAME = False
SHOW_GAZE_MAP_WINDOW = False

AUTO_SAVE_ON_EXIT = True

TRACKING_TEST_HOLD_SECONDS = 2.0  # جهت‌های left/right/up/down هنوز هر 2 ثانیه عوض می‌شوند
TRACKING_TEST_IGNORE_SECONDS = 0.80  # برای جهت‌های بیرونی، 0.8 ثانیه اول برای واکنش چشم نمره‌گذاری نمی‌شود

# center در تست توپ سخت‌تر از جهت‌های بیرونی است، چون معمولاً بعد از حرکت چشم از چپ/راست/بالا/پایین می‌آید.
# بنابراین فقط برای هدف center کمی زمان و ignore جدا داریم؛ منطق live مدل را تغییر نمی‌دهیم.
CENTER_TARGET_HOLD_SECONDS = 2.50
CENTER_TARGET_IGNORE_SECONDS = 1.00

# نکته مهم:
# برای هدف center، امتیازدهی تست از یک رأی کمکی feature-based استفاده می‌کند.
# یعنی اگر چشم از نظر ویژگی‌ها به مرکز کالیبره‌شده نزدیک شده باشد، برای scoring همان هدف center حساب می‌شود،
# حتی اگر live stable_gaze برای چند فریم هنوز بالا/پایین/چپ/راست نشان دهد.
# این فقط روی نمره تست توپ اثر دارد و خروجی live مدل را دستکاری نمی‌کند.
CENTER_TARGET_FEATURE_SCORING_ENABLED = True
CENTER_TARGET_DELTA_MEAN_X_THRESHOLD = 0.070
CENTER_TARGET_DELTA_MEAN_Y_THRESHOLD = 0.050
CENTER_TARGET_DELTA_LID_Y_THRESHOLD = 0.085
CENTER_TARGET_DELTA_EYE_OPEN_THRESHOLD = 0.085
CENTER_TARGET_DELTA_SINGLE_EYE_X_THRESHOLD = 0.090
CENTER_TARGET_DELTA_SINGLE_EYE_Y_THRESHOLD = 0.070
CENTER_TARGET_MIN_EVIDENCE = 5

# اگر چشم واقعاً خیلی از مرکز دور باشد، حتی در هدف center هم نباید center حساب شود.
CENTER_TARGET_HARD_BLOCK_MEAN_X = 0.140
CENTER_TARGET_HARD_BLOCK_MEAN_Y = 0.110
CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_X = 0.160
CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_Y = 0.130

TRACKING_TARGET_RADIUS = 26
TRACKING_TARGET_COLOR = (0, 165, 255)

# پنجره جدا و تمام‌صفحه برای نمایش توپ
# توپ در این پنجره حرکت می‌کند، نه روی فریم وبکم.
# بنابراین کاربر واقعاً باید به چپ/راست/بالا/پایین مانیتور نگاه کند.
TARGET_SCREEN_WINDOW_NAME = "Full Screen Ball Target"
TARGET_SCREEN_DEFAULT_WIDTH = 1920
TARGET_SCREEN_DEFAULT_HEIGHT = 1080
TARGET_SCREEN_FULLSCREEN = True
TARGET_SCREEN_BG_COLOR = (8, 8, 8)
TARGET_SCREEN_MARGIN_X = 0.08
TARGET_SCREEN_MARGIN_Y = 0.10

# وقتی تست توپ شروع می‌شود، فقط پنجره توپ نمایش داده می‌شود
# تا پنجره‌های دوربین/نقشه روی توپ نیایند.
SHOW_ONLY_TARGET_DURING_TEST = True

# تلاش می‌کند پنجره توپ همیشه روی بقیه پنجره‌ها بماند.
TARGET_SCREEN_ALWAYS_ON_TOP = True

# تست کامل همراه با center:
# در این نسخه ترتیب جهت‌ها در هر بار شروع تست به صورت تصادفی ساخته می‌شود،
# اما center بین جهت‌ها باقی می‌ماند تا هم مرکز تست شود و هم مدل ترتیب ثابت را حفظ نکند.
RANDOMIZE_TRACKING_SEQUENCE = True
TRACKING_DIRECTIONS = ["left", "right", "up", "down"]


def make_random_tracking_sequence():
    directions = TRACKING_DIRECTIONS.copy()
    random.shuffle(directions)

    seq = ["center"]
    for direction in directions:
        seq.append(direction)
        seq.append("center")

    return seq


tracking_test_sequence = make_random_tracking_sequence() if RANDOMIZE_TRACKING_SEQUENCE else [
    "center",
    "left",
    "center",
    "right",
    "center",
    "up",
    "center",
    "down",
    "center"
]

GAZE_LABEL_COLORS = {
    "center": (0, 255, 255),
    "left": (255, 120, 0),
    "right": (0, 180, 255),
    "up": (0, 255, 0),
    "down": (0, 0, 255),
    "unknown": (180, 180, 180),
}


# ============================================================
# کمک مخصوص برای بهتر شدن تشخیص UP
# ============================================================
# هدف:
# 1. اگر نگاه بالا است ولی مدل خام center/right/left گفت،
#    در صورت وجود شواهد کافی کمک کنیم up شود.
# 2. اگر نگاه پایین است، اشتباهی به عنوان up حساب نشود.

UP_CONF_THRESHOLD = 0.32
UP_MIN_VOTES_TO_CHANGE = 1
UP_PROBA_CLOSE_MARGIN = 0.18

UP_DELTA_MEAN_Y_THRESHOLD = -0.010
UP_DELTA_LID_Y_THRESHOLD = -0.012
UP_DELTA_EYE_OPEN_THRESHOLD = 0.012
UP_MIN_EVIDENCE = 2

# وقتی شواهد بالا خیلی قوی باشد،
# حتی اگر raw مدل right یا left شد، اجازه می‌دهیم به up اصلاح شود.
UP_STRONG_CONF_THRESHOLD = 0.25
UP_STRONG_EVIDENCE = 4
UP_RAW_CLOSE_MARGIN = 0.22

# وقتی شواهد نگاه بالا خیلی قوی است،
# حتی اگر مدل هنوز center را قوی‌تر بداند، اجازه می‌دهیم center به up اصلاح شود.
# این برای حالتی است که UP ev=4 ولی خروجی هنوز center مانده بود.
UP_FORCE_EVIDENCE = 4
UP_FORCE_PROB_THRESHOLD = 0.28
UP_FORCE_CENTER_MARGIN = 0.38

# اگر چشم نسبت به مرکز خیلی بسته‌تر شد، احتمالاً نگاه پایین است.
# پس اجازه نمی‌دهیم helper بالا فعال شود.
DOWN_OPEN_BLOCK_THRESHOLD = -0.025


# ============================================================
# کمک مخصوص برای بهتر شدن تشخیص DOWN
# ============================================================
# مشکل پایین این است که گاهی raw=down می‌شود،
# اما confidence کم است یا stable_gaze دیر از center به down تغییر می‌کند.

DOWN_CONF_THRESHOLD = 0.30
DOWN_MIN_VOTES_TO_CHANGE = 1
DOWN_PROBA_CLOSE_MARGIN = 0.22

# وقتی نگاه پایین می‌رود، mean_y معمولاً مثبت‌تر می‌شود.
DOWN_DELTA_MEAN_Y_THRESHOLD = 0.020

# وقتی نگاه پایین می‌رود، چشم معمولاً بسته‌تر می‌شود.
DOWN_DELTA_EYE_OPEN_THRESHOLD = -0.030

# در تست‌های تو، مقدار lid هم برای down کمتر می‌شد.
DOWN_DELTA_LID_Y_THRESHOLD = -0.020

DOWN_MIN_EVIDENCE = 2
DOWN_STRONG_CONF_THRESHOLD = 0.25
DOWN_STRONG_EVIDENCE = 3
DOWN_RAW_CLOSE_MARGIN = 0.25


# ============================================================
# Load glasses model
# ============================================================
if not os.path.exists(GLASSES_MODEL_PATH):
    raise FileNotFoundError(f"Glasses model not found: {GLASSES_MODEL_PATH}")

glasses_model = tf.keras.models.load_model(GLASSES_MODEL_PATH)
print("[INFO] Glasses model loaded.")


# ============================================================
# Load gaze model
# ============================================================
if not os.path.exists(GAZE_MODEL_PATH):
    raise FileNotFoundError(f"Gaze model not found: {GAZE_MODEL_PATH}")

if not os.path.exists(GAZE_ENCODER_PATH):
    raise FileNotFoundError(f"Label encoder not found: {GAZE_ENCODER_PATH}")

gaze_model = joblib.load(GAZE_MODEL_PATH)
label_encoder = joblib.load(GAZE_ENCODER_PATH)

print("[INFO] Gaze direction model loaded.")
print("[INFO] Labels:", list(label_encoder.classes_))


feature_columns = None

if os.path.exists(GAZE_META_PATH):
    try:
        with open(GAZE_META_PATH, "r", encoding="utf-8") as f:
            gaze_meta = json.load(f)

        feature_columns = gaze_meta.get("feature_columns", None)
        print("[INFO] Gaze metadata loaded.")

    except Exception as e:
        print("[WARNING] Could not read gaze_model_metadata.json:", e)


if not feature_columns:
    feature_columns = [
        "left_rel_x",
        "left_rel_y",
        "right_rel_x",
        "right_rel_y",
        "mean_x",
        "mean_y",
        "mean_lid_y",
        "mean_eye_open",
        "delta_mean_x",
        "delta_mean_y",
        "delta_lid_y",
        "delta_eye_open",
        "left_delta_x",
        "left_delta_y",
        "right_delta_x",
        "right_delta_y",
        "left_delta_lid_y",
        "right_delta_lid_y",
        "left_delta_eye_open",
        "right_delta_eye_open",
    ]

print("[INFO] Feature columns used by live app:")
print(feature_columns)


# ============================================================
# Super Resolution
# ============================================================
sr = None

if USE_SUPER_RESOLUTION:
    try:
        if os.path.exists(SR_MODEL_PATH) and hasattr(cv2, "dnn_superres"):
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(SR_MODEL_PATH)
            sr.setModel("espcn", 4)
            print("[INFO] Super Resolution ESPCN x4 loaded successfully.")
        else:
            print("[WARNING] ESPCN_x4.pb or dnn_superres not found. Falling back to normal resize.")
            sr = None

    except Exception as e:
        print("[WARNING] Could not initialize Super Resolution:", e)
        sr = None


# ============================================================
# Helper functions
# ============================================================
def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    face_rgb = face_rgb.astype(np.float32) / 255.0
    return np.expand_dims(face_rgb, axis=0)


def valid_box(x1, y1, x2, y2):
    return x2 > x1 and y2 > y1


def clamp_box(x1, y1, x2, y2, W, H):
    x1 = max(0, min(W - 1, int(x1)))
    y1 = max(0, min(H - 1, int(y1)))
    x2 = max(0, min(W, int(x2)))
    y2 = max(0, min(H, int(y2)))
    return x1, y1, x2, y2


def draw_quality_box(frame, x1, y1, x2, y2, color, thickness):
    """
    همان کادر قبلی را با کیفیت بهتر رسم می‌کند.
    تعداد کادرها را زیاد نمی‌کند.
    فقط به جای خط ساده، از LINE_AA برای نرم شدن لبه‌ها استفاده می‌شود.
    """
    cv2.rectangle(
        frame,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_quality_circle(frame, cx, cy, radius, color, thickness):
    """
    دایره قبلی مردمک/iris را با خط نرم‌تر رسم می‌کند.
    اندازه و تعداد دایره‌ها تغییر نمی‌کند.
    """
    cv2.circle(
        frame,
        (int(cx), int(cy)),
        int(radius),
        color,
        thickness,
        cv2.LINE_AA
    )


def smooth_box(prev_box, new_box, alpha=0.72):
    if new_box is None:
        return prev_box

    if prev_box is None:
        return tuple(int(v) for v in new_box)

    smoothed = []

    for old_v, new_v in zip(prev_box, new_box):
        smoothed.append(int(alpha * old_v + (1.0 - alpha) * new_v))

    return tuple(smoothed)


def smooth_point(prev_point, new_point, alpha=0.72):
    if new_point is None:
        return prev_point

    if prev_point is None:
        return tuple(float(v) for v in new_point)

    return tuple(
        alpha * float(old_v) + (1.0 - alpha) * float(new_v)
        for old_v, new_v in zip(prev_point, new_point)
    )


def smooth_feature_dict(prev_dict, new_dict, alpha=0.55):
    if prev_dict is None:
        return dict(new_dict)

    out = {}

    for key, value in new_dict.items():
        old_value = prev_dict.get(key, value)
        out[key] = float(alpha * old_value + (1.0 - alpha) * value)

    return out


def bbox_from_landmarks(lms, idxs, W, H, pad=0.0):
    xs = [lms[i].x for i in idxs]
    ys = [lms[i].y for i in idxs]

    x1 = int(min(xs) * W)
    y1 = int(min(ys) * H)
    x2 = int(max(xs) * W)
    y2 = int(max(ys) * H)

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 0 or bh <= 0:
        return 0, 0, 0, 0

    p = int(max(bw, bh) * pad)

    return clamp_box(
        x1 - p,
        y1 - p,
        x2 + p,
        y2 + p,
        W,
        H
    )


def face_bbox_from_facemesh(lms, W, H, pad=0.12):
    idxs = list(range(0, min(468, len(lms))))

    xs = [lms[i].x for i in idxs]
    ys = [lms[i].y for i in idxs]

    x1 = int(min(xs) * W)
    y1 = int(min(ys) * H)
    x2 = int(max(xs) * W)
    y2 = int(max(ys) * H)

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 0 or bh <= 0:
        return 0, 0, 0, 0

    px = int(bw * pad)
    py = int(bh * pad)

    return clamp_box(
        x1 - px,
        y1 - py,
        x2 + px,
        y2 + py,
        W,
        H
    )


def iris_center(lms, iris_ids, W, H):
    xs = [lms[i].x * W for i in iris_ids]
    ys = [lms[i].y * H for i in iris_ids]

    cx = float(np.mean(xs))
    cy = float(np.mean(ys))

    return cx, cy


def point_xy(lms, idx, W, H):
    return np.array(
        [lms[idx].x * W, lms[idx].y * H],
        dtype=np.float32
    )


def iris_lid_vertical_ratio(lms, iris_ids, upper_lid_ids, lower_lid_ids, H):
    iris_y = np.mean([lms[i].y * H for i in iris_ids])
    upper_y = np.mean([lms[i].y * H for i in upper_lid_ids])
    lower_y = np.mean([lms[i].y * H for i in lower_lid_ids])

    eye_height = lower_y - upper_y

    if eye_height <= 1:
        return 0.5

    ratio = (iris_y - upper_y) / eye_height
    return float(np.clip(ratio, 0, 1))


def eye_open_ratio(
    lms,
    left_corner_id,
    right_corner_id,
    upper_lid_ids,
    lower_lid_ids,
    W,
    H
):
    upper_y = np.mean([lms[i].y * H for i in upper_lid_ids])
    lower_y = np.mean([lms[i].y * H for i in lower_lid_ids])

    eye_height = abs(lower_y - upper_y)

    p1 = point_xy(lms, left_corner_id, W, H)
    p2 = point_xy(lms, right_corner_id, W, H)

    eye_width = float(np.linalg.norm(p2 - p1))

    if eye_width <= 1:
        return 0.0

    ratio = eye_height / eye_width
    return float(np.clip(ratio, 0, 1))


def apply_clahe_bgr(img):
    if img is None or img.size == 0:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))

    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def unsharp_mask(img, amount=0.8, radius=1.0):
    if img is None or img.size == 0:
        return img

    blurred = cv2.GaussianBlur(img, (0, 0), radius)

    return cv2.addWeighted(
        img,
        1.0 + amount,
        blurred,
        -amount,
        0
    )


def upscale_eye(eye, output_size=(320, 320)):
    if eye is None or eye.size == 0:
        return None

    h, w = eye.shape[:2]

    if h < 2 or w < 2:
        return None

    eye_clean = cv2.bilateralFilter(eye, 5, 40, 40)

    if sr is not None:
        try:
            sr_out = sr.upsample(eye_clean)
            final = cv2.resize(
                sr_out,
                output_size,
                interpolation=cv2.INTER_CUBIC
            )

        except Exception:
            final = cv2.resize(
                eye_clean,
                output_size,
                interpolation=cv2.INTER_LANCZOS4
            )
    else:
        final = cv2.resize(
            eye_clean,
            output_size,
            interpolation=cv2.INTER_LANCZOS4
        )

    final = apply_clahe_bgr(final)
    final = unsharp_mask(final, amount=0.8, radius=1.0)

    return final


def compute_stability(history):
    if len(history) < STABLE_WINDOW:
        return False, 999.0, 999.0, 999.0

    arr = np.array(history, dtype=np.float32)
    stds = np.std(arr, axis=0)

    rel_std = float(max(
        stds[0],
        stds[1],
        stds[3],
        stds[4],
        stds[5],
        stds[6]
    ))

    lid_std = float(max(
        stds[2],
        stds[7],
        stds[8]
    ))

    open_std = float(max(
        stds[9],
        stds[10]
    ))

    is_stable = (
        rel_std <= STABILITY_REL_STD_LIMIT
        and lid_std <= STABILITY_LID_STD_LIMIT
        and open_std <= STABILITY_OPEN_STD_LIMIT
    )

    return is_stable, rel_std, lid_std, open_std


def make_feature_row(features, center_values):
    if center_values is None:
        center_values = features

    delta_mean_x = features["mean_x"] - center_values["mean_x"]
    delta_mean_y = features["mean_y"] - center_values["mean_y"]
    delta_lid_y = features["mean_lid_y"] - center_values["mean_lid_y"]
    delta_eye_open = features["mean_eye_open"] - center_values["mean_eye_open"]

    left_delta_x = features["left_rel_x"] - center_values["left_rel_x"]
    left_delta_y = features["left_rel_y"] - center_values["left_rel_y"]

    right_delta_x = features["right_rel_x"] - center_values["right_rel_x"]
    right_delta_y = features["right_rel_y"] - center_values["right_rel_y"]

    left_delta_lid_y = features["left_lid_y"] - center_values["left_lid_y"]
    right_delta_lid_y = features["right_lid_y"] - center_values["right_lid_y"]

    left_delta_eye_open = features["left_eye_open"] - center_values["left_eye_open"]
    right_delta_eye_open = features["right_eye_open"] - center_values["right_eye_open"]

    return {
        "left_rel_x": features["left_rel_x"],
        "left_rel_y": features["left_rel_y"],
        "right_rel_x": features["right_rel_x"],
        "right_rel_y": features["right_rel_y"],

        "mean_x": features["mean_x"],
        "mean_y": features["mean_y"],

        "left_lid_y": features["left_lid_y"],
        "right_lid_y": features["right_lid_y"],
        "mean_lid_y": features["mean_lid_y"],

        "left_eye_open": features["left_eye_open"],
        "right_eye_open": features["right_eye_open"],
        "mean_eye_open": features["mean_eye_open"],

        "delta_mean_x": delta_mean_x,
        "delta_mean_y": delta_mean_y,
        "delta_lid_y": delta_lid_y,
        "delta_eye_open": delta_eye_open,

        "left_delta_x": left_delta_x,
        "left_delta_y": left_delta_y,
        "right_delta_x": right_delta_x,
        "right_delta_y": right_delta_y,

        "left_delta_lid_y": left_delta_lid_y,
        "right_delta_lid_y": right_delta_lid_y,

        "left_delta_eye_open": left_delta_eye_open,
        "right_delta_eye_open": right_delta_eye_open,
    }



def detect_center_like(feature_row):
    """
    تشخیص کمکی center بر اساس فاصله ویژگی‌های فعلی از مقدار کالیبره‌شده مرکز.

    نسخه اصلاح‌شده:
    - محدوده center کوچک‌تر شده است.
    - علاوه بر mean_x و mean_y، جابه‌جایی عمودی هر دو چشم هم بررسی می‌شود.
    - هدف این است که نگاه‌های کمی بالا/پایین اشتباهاً center حساب نشوند.
    """
    delta_mean_x = float(feature_row.get("delta_mean_x", 0.0))
    delta_mean_y = float(feature_row.get("delta_mean_y", 0.0))
    delta_lid_y = float(feature_row.get("delta_lid_y", 0.0))
    delta_eye_open = float(feature_row.get("delta_eye_open", 0.0))

    left_delta_x = float(feature_row.get("left_delta_x", 0.0))
    right_delta_x = float(feature_row.get("right_delta_x", 0.0))
    left_delta_y = float(feature_row.get("left_delta_y", 0.0))
    right_delta_y = float(feature_row.get("right_delta_y", 0.0))

    checks = {
        "mean_x": abs(delta_mean_x) <= CENTER_DELTA_MEAN_X_THRESHOLD,
        "mean_y": abs(delta_mean_y) <= CENTER_DELTA_MEAN_Y_THRESHOLD,
        "lid_y": abs(delta_lid_y) <= CENTER_DELTA_LID_Y_THRESHOLD,
        "eye_open": abs(delta_eye_open) <= CENTER_DELTA_EYE_OPEN_THRESHOLD,
        "left_x": abs(left_delta_x) <= CENTER_DELTA_SINGLE_EYE_X_THRESHOLD,
        "right_x": abs(right_delta_x) <= CENTER_DELTA_SINGLE_EYE_X_THRESHOLD,
        "left_y": abs(left_delta_y) <= CENTER_DELTA_SINGLE_EYE_Y_THRESHOLD,
        "right_y": abs(right_delta_y) <= CENTER_DELTA_SINGLE_EYE_Y_THRESHOLD,
    }

    center_evidence = sum(1 for ok in checks.values() if ok)

    # mean_x و mean_y و همچنین y هر دو چشم باید واقعاً نزدیک مرکز باشند.
    # این شرط جلوی این را می‌گیرد که نگاه کمی بالا/پایین به عنوان center قفل شود.
    center_like = (
        checks["mean_x"]
        and checks["mean_y"]
        and checks["left_y"]
        and checks["right_y"]
        and center_evidence >= CENTER_MIN_EVIDENCE
    )


    return center_like, center_evidence, checks


def detect_center_live_guard_like(feature_row):
    """
    محافظ Live برای مرکز.

    تفاوت با detect_center_like:
    - detect_center_like سخت‌گیر است و خروجی live را فقط وقتی خیلی مطمئن باشد center می‌کند.
    - این تابع کمی منعطف‌تر است، اما فقط وقتی استفاده می‌شود که شواهد جهت‌دار ضعیف باشند.
      بنابراین اگر کاربر واقعاً بالا/پایین/چپ/راست نگاه کند و evidence قوی باشد، این guard فعال نمی‌شود.
    """
    if feature_row is None:
        return False, 0, {}

    delta_mean_x = float(feature_row.get("delta_mean_x", 0.0))
    delta_mean_y = float(feature_row.get("delta_mean_y", 0.0))
    delta_lid_y = float(feature_row.get("delta_lid_y", 0.0))
    delta_eye_open = float(feature_row.get("delta_eye_open", 0.0))

    left_delta_x = float(feature_row.get("left_delta_x", 0.0))
    right_delta_x = float(feature_row.get("right_delta_x", 0.0))
    left_delta_y = float(feature_row.get("left_delta_y", 0.0))
    right_delta_y = float(feature_row.get("right_delta_y", 0.0))

    hard_block = (
        abs(delta_mean_x) > CENTER_LIVE_GUARD_HARD_BLOCK_MEAN_X
        or abs(delta_mean_y) > CENTER_LIVE_GUARD_HARD_BLOCK_MEAN_Y
        or abs(left_delta_x) > CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_X
        or abs(right_delta_x) > CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_X
        or abs(left_delta_y) > CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_Y
        or abs(right_delta_y) > CENTER_LIVE_GUARD_HARD_BLOCK_SINGLE_EYE_Y
    )

    if hard_block:
        return False, 0, {"hard_block": True}

    checks = {
        "mean_x": abs(delta_mean_x) <= CENTER_LIVE_GUARD_DELTA_MEAN_X_THRESHOLD,
        "mean_y": abs(delta_mean_y) <= CENTER_LIVE_GUARD_DELTA_MEAN_Y_THRESHOLD,
        "lid_y": abs(delta_lid_y) <= CENTER_LIVE_GUARD_DELTA_LID_Y_THRESHOLD,
        "eye_open": abs(delta_eye_open) <= CENTER_LIVE_GUARD_DELTA_EYE_OPEN_THRESHOLD,
        "left_x": abs(left_delta_x) <= CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_X_THRESHOLD,
        "right_x": abs(right_delta_x) <= CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_X_THRESHOLD,
        "left_y": abs(left_delta_y) <= CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_Y_THRESHOLD,
        "right_y": abs(right_delta_y) <= CENTER_LIVE_GUARD_DELTA_SINGLE_EYE_Y_THRESHOLD,
    }

    center_evidence = sum(1 for ok in checks.values() if ok)

    center_guard_like = (
        checks["mean_x"]
        and checks["mean_y"]
        and center_evidence >= CENTER_LIVE_GUARD_MIN_EVIDENCE
    )

    return center_guard_like, center_evidence, checks


def predict_gaze(feature_row, current_stable_gaze, prediction_history):
    model_input = {}

    for col in feature_columns:
        model_input[col] = float(feature_row.get(col, 0.0))

    df = pd.DataFrame([model_input], columns=feature_columns)

    pred_encoded = gaze_model.predict(df)[0]
    raw_label = label_encoder.inverse_transform([pred_encoded])[0]

    confidence = 0.0
    proba_dict = {}

    if hasattr(gaze_model, "predict_proba"):
        proba = gaze_model.predict_proba(df)[0]
        confidence = float(np.max(proba))

        for cls_name, cls_prob in zip(label_encoder.classes_, proba):
            proba_dict[str(cls_name)] = float(cls_prob)

    up_prob = proba_dict.get("up", 0.0)
    center_prob = proba_dict.get("center", 0.0)
    down_prob = proba_dict.get("down", 0.0)

    delta_mean_x = float(feature_row.get("delta_mean_x", 0.0))
    delta_mean_y = float(feature_row.get("delta_mean_y", 0.0))
    delta_lid_y = float(feature_row.get("delta_lid_y", 0.0))
    delta_eye_open = float(feature_row.get("delta_eye_open", 0.0))

    left_delta_x = float(feature_row.get("left_delta_x", 0.0))
    right_delta_x = float(feature_row.get("right_delta_x", 0.0))
    left_delta_y = float(feature_row.get("left_delta_y", 0.0))
    right_delta_y = float(feature_row.get("right_delta_y", 0.0))

    left_delta_lid_y = float(feature_row.get("left_delta_lid_y", 0.0))
    right_delta_lid_y = float(feature_row.get("right_delta_lid_y", 0.0))

    # شواهد افقی را قبل از helperهای بالا/پایین حساب می‌کنیم.
    # دلیل: قبلاً گاهی نگاه چپ به خاطر تغییرات پلک/mean_y به up تبدیل می‌شد.
    # اگر شواهد افقی وجود داشته باشد، UP helper اجازه ندارد left/right واقعی را بخورد.
    horizontal_evidence = 0

    if abs(delta_mean_x) > HORIZONTAL_EVIDENCE_MEAN_X_THRESHOLD:
        horizontal_evidence += 1

    if abs(left_delta_x) > HORIZONTAL_EVIDENCE_SINGLE_X_THRESHOLD:
        horizontal_evidence += 1

    if abs(right_delta_x) > HORIZONTAL_EVIDENCE_SINGLE_X_THRESHOLD:
        horizontal_evidence += 1

    # مقدار اولیه؛ center override پایین‌تر و بعد از محاسبه شواهد up/down تصمیم می‌گیرد.
    center_override_applied = False

    # ============================================================
    # UP helper
    # ============================================================
    up_evidence = 0

    if delta_mean_y < UP_DELTA_MEAN_Y_THRESHOLD:
        up_evidence += 1

    if delta_lid_y < UP_DELTA_LID_Y_THRESHOLD:
        up_evidence += 1

    if left_delta_lid_y < UP_DELTA_LID_Y_THRESHOLD:
        up_evidence += 1

    if right_delta_lid_y < UP_DELTA_LID_Y_THRESHOLD:
        up_evidence += 1

    if delta_eye_open > UP_DELTA_EYE_OPEN_THRESHOLD:
        up_evidence += 1

    down_like_for_up_block = delta_eye_open < DOWN_OPEN_BLOCK_THRESHOLD
    effective_up_evidence = 0 if down_like_for_up_block else up_evidence

    # اگر center override فعال شده، دیگر up/down helper اجازه ندارد آن را خراب کند.
    if not center_override_applied:
        if raw_label == "center" and not down_like_for_up_block:
            if (
                up_prob >= UP_CONF_THRESHOLD
                and (center_prob - up_prob) <= UP_PROBA_CLOSE_MARGIN
                and effective_up_evidence >= UP_MIN_EVIDENCE
            ):
                raw_label = "up"
                confidence = up_prob

        if raw_label == "center" and not down_like_for_up_block:
            if (
                up_prob >= UP_FORCE_PROB_THRESHOLD
                and (center_prob - up_prob) <= UP_FORCE_CENTER_MARGIN
                and effective_up_evidence >= UP_FORCE_EVIDENCE
            ):
                raw_label = "up"
                confidence = up_prob

        if raw_label not in ["up", "down"] and not down_like_for_up_block:
            # اگر مدل چپ/راست دیده و شواهد افقی هم داریم، به up تبدیل نکن.
            # این دقیقاً مشکل قاطی شدن بالا و چپ را کم می‌کند.
            allow_up_from_non_vertical = (
                raw_label == "center"
                or (
                    raw_label in ["left", "right"]
                    and horizontal_evidence == 0
                    and effective_up_evidence >= (UP_STRONG_EVIDENCE + 1)
                )
            )

            if (
                allow_up_from_non_vertical
                and up_prob >= UP_STRONG_CONF_THRESHOLD
                and (confidence - up_prob) <= UP_RAW_CLOSE_MARGIN
                and effective_up_evidence >= UP_STRONG_EVIDENCE
            ):
                raw_label = "up"
                confidence = up_prob

    # ============================================================
    # DOWN helper
    # ============================================================
    down_evidence = 0

    if delta_mean_y > DOWN_DELTA_MEAN_Y_THRESHOLD:
        down_evidence += 1

    if left_delta_y > DOWN_DELTA_MEAN_Y_THRESHOLD:
        down_evidence += 1

    if right_delta_y > DOWN_DELTA_MEAN_Y_THRESHOLD:
        down_evidence += 1

    if delta_eye_open < DOWN_DELTA_EYE_OPEN_THRESHOLD:
        down_evidence += 1

    if delta_lid_y < DOWN_DELTA_LID_Y_THRESHOLD:
        down_evidence += 1

    # horizontal_evidence بالاتر و با آستانه جدا محاسبه شده است؛
    # اینجا دیگر آن را reset نمی‌کنیم تا left/right واقعی توسط center یا up خورده نشود.

    # ============================================================
    # CENTER override helper - نسخه محافظه‌کارتر
    # ============================================================
    center_like, center_evidence, center_checks = detect_center_like(feature_row)
    center_override_applied = False

    # اگر شواهد بالا/پایین یا چپ/راست دیده شود، center نباید غالب شود.
    vertical_direction_evidence = (
        abs(delta_mean_y) > CENTER_BLOCK_VERTICAL_DELTA_Y
        or effective_up_evidence >= CENTER_BLOCK_UP_EVIDENCE
        or down_evidence >= CENTER_BLOCK_DOWN_EVIDENCE
    )

    horizontal_direction_evidence = (
        horizontal_evidence > 0
        or abs(delta_mean_x) > CENTER_BLOCK_HORIZONTAL_DELTA_X
        or abs(left_delta_x) > CENTER_DELTA_SINGLE_EYE_X_THRESHOLD
        or abs(right_delta_x) > CENTER_DELTA_SINGLE_EYE_X_THRESHOLD
    )

    # اگر خود مدل چپ/راست را با اطمینان مناسب دیده باشد،
    # center نباید آن را override کند. مشکل نسخه قبل همین بود که left/right گاهی center می‌شد.
    strong_horizontal_model_vote = (
        raw_label in ["left", "right"]
        and confidence >= STRONG_HORIZONTAL_MODEL_CONF_THRESHOLD
    )

    allow_center_override = (
        CENTER_OVERRIDE_ENABLED
        and center_like
        and not vertical_direction_evidence
        and not horizontal_direction_evidence
        and not strong_horizontal_model_vote
    )

    if allow_center_override:
        raw_label = "center"
        confidence = max(float(confidence), CENTER_RULE_CONFIDENCE)
        center_override_applied = True

    if not center_override_applied:
        if raw_label == "center":
            if (
                down_prob >= DOWN_CONF_THRESHOLD
                and (center_prob - down_prob) <= DOWN_PROBA_CLOSE_MARGIN
                and down_evidence >= DOWN_MIN_EVIDENCE
            ):
                raw_label = "down"
                confidence = down_prob

        if raw_label not in ["down", "up"]:
            if (
                down_prob >= DOWN_STRONG_CONF_THRESHOLD
                and (confidence - down_prob) <= DOWN_RAW_CLOSE_MARGIN
                and down_evidence >= DOWN_STRONG_EVIDENCE
            ):
                raw_label = "down"
                confidence = down_prob

    # ============================================================
    # LIVE CENTER GUARD
    # ============================================================
    # اگر کاربر واقعاً مرکز را نگاه می‌کند، مدل خام گاهی با احتمال متوسط up/down/left/right می‌گوید.
    # در آن حالت معمولاً evidence جهت‌دار ضعیف است. این guard فقط همان حالت را به center برمی‌گرداند.
    # اگر evidence بالا/پایین/چپ/راست قوی باشد، guard فعال نمی‌شود تا جهت واقعی خراب نشود.
    if CENTER_LIVE_GUARD_ENABLED:
        center_guard_like, center_guard_evidence, _ = detect_center_live_guard_like(feature_row)

        weak_vertical_as_center = (
            raw_label == "up"
            and effective_up_evidence <= CENTER_LIVE_GUARD_MAX_UP_EVIDENCE
            and up_prob < 0.62
            and center_guard_like
        ) or (
            raw_label == "down"
            and down_evidence <= CENTER_LIVE_GUARD_MAX_DOWN_EVIDENCE
            and down_prob < 0.62
            and center_guard_like
        )

        # محافظ مرکز را برای چپ/راست غیرفعال می‌کنیم.
        # چون چپ/راست معمولاً به شکل افقی ظریف دیده می‌شود و guard قبلی آن را center می‌کرد.
        # اگر بعداً center واقعاً با left/right اشتباه شد، باید جداگانه با شرط‌های خیلی سخت‌تر برگردد.
        weak_horizontal_as_center = (
            CENTER_LIVE_GUARD_ENABLE_HORIZONTAL
            and raw_label in ["left", "right"]
            and confidence < STRONG_HORIZONTAL_MODEL_CONF_THRESHOLD
            and center_prob >= 0.18
            and horizontal_evidence == 0
            and center_guard_like
        )

        if weak_vertical_as_center or weak_horizontal_as_center:
            raw_label = "center"
            confidence = max(float(confidence), CENTER_LIVE_GUARD_CONFIDENCE)
            center_override_applied = True

    # ============================================================
    # رأی‌گیری روی چند فریم
    # ============================================================
    previous_last_vote = prediction_history[-1] if len(prediction_history) > 0 else None

    if raw_label == "up":
        if confidence >= UP_CONF_THRESHOLD:
            prediction_history.append(raw_label)

    elif raw_label == "down":
        if confidence >= DOWN_CONF_THRESHOLD:
            prediction_history.append(raw_label)

    elif raw_label == "center":
        # center override با confidence بالا وارد تاریخچه می‌شود
        # تا خروجی سریع‌تر از جهت قبلی به center برگردد.
        if confidence >= GAZE_CONF_THRESHOLD:
            prediction_history.append(raw_label)

    else:
        if confidence >= GAZE_CONF_THRESHOLD:
            prediction_history.append(raw_label)

    # ------------------------------------------------------------
    # FAST SWITCH
    # ------------------------------------------------------------
    # مشکل قبلی این بود که چند رأی قدیمی داخل prediction_history می‌ماند
    # و باعث می‌شد وقتی نگاه از یک جهت به جهت دیگر می‌رود،
    # stable_gaze دیر عوض شود.
    #
    # نسخه اصلاح‌شده واقعی برای random 2sec:
    # اگر raw_label جدید با confidence/evidence کافی دیده شود، دیگر منتظر رأی قبلی نمی‌مانیم.
    # در تست تصادفی و سریع، شرط previous_last_vote باعث می‌شد stable_gaze یک هدف عقب بماند.
    if (
        FAST_SWITCH_ENABLED
        and current_stable_gaze is not None
        and raw_label is not None
        and raw_label != current_stable_gaze
    ):
        fast_switch_allowed = False

        if raw_label in ["left", "right"]:
            fast_switch_allowed = confidence >= FAST_SWITCH_CONF_THRESHOLD

        elif raw_label == "center":
            fast_switch_allowed = confidence >= GAZE_CONF_THRESHOLD

        elif raw_label == "up":
            fast_switch_allowed = (
                confidence >= UP_CONF_THRESHOLD
                or effective_up_evidence >= UP_MIN_EVIDENCE
            )

        elif raw_label == "down":
            fast_switch_allowed = (
                confidence >= DOWN_CONF_THRESHOLD
                or down_evidence >= DOWN_MIN_EVIDENCE
            )

        if fast_switch_allowed:
            # Ultra-fast mode:
            # وقتی شواهد یک جهت جدید کافی است، همان لحظه stable_gaze عوض می‌شود
            # و رأی‌های قدیمی حذف می‌شوند. این بخش بیشترین کاهش تأخیر را ایجاد می‌کند.
            current_stable_gaze = raw_label
            prediction_history.clear()
            for _ in range(max(1, int(FAST_SWITCH_REPEAT))):
                prediction_history.append(raw_label)

    if len(prediction_history) == 0:
        return (
            current_stable_gaze,
            raw_label,
            confidence,
            effective_up_evidence,
            up_prob,
            center_prob,
            down_evidence,
            down_prob
        )

    counts = Counter(prediction_history)
    best_label, best_count = counts.most_common(1)[0]

    if current_stable_gaze is None:
        current_stable_gaze = best_label

    elif best_label != current_stable_gaze:
        if best_label == "up":
            if best_count >= UP_MIN_VOTES_TO_CHANGE:
                current_stable_gaze = best_label

        elif best_label == "down":
            if best_count >= DOWN_MIN_VOTES_TO_CHANGE:
                current_stable_gaze = best_label

        elif best_label == "center":
            # مرکز هم در نسخه سریع با یک رأی معتبر پذیرفته می‌شود،
            # اما center override همچنان سخت‌گیرانه باقی مانده است.
            if best_count >= 1:
                current_stable_gaze = best_label

        else:
            if best_count >= GAZE_MIN_VOTES_TO_CHANGE:
                current_stable_gaze = best_label

    return (
        current_stable_gaze,
        raw_label,
        confidence,
        effective_up_evidence,
        up_prob,
        center_prob,
        down_evidence,
        down_prob
    )




# ============================================================
# Helper functions: full screen target window
# ============================================================
def get_primary_screen_size(default_w=TARGET_SCREEN_DEFAULT_WIDTH, default_h=TARGET_SCREEN_DEFAULT_HEIGHT):
    """
    اندازه مانیتور اصلی را می‌گیرد.
    اگر به هر دلیل نشد، از مقدار پیش‌فرض 1920x1080 استفاده می‌شود.
    """
    try:
        import ctypes
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

        w = int(user32.GetSystemMetrics(0))
        h = int(user32.GetSystemMetrics(1))

        if w > 0 and h > 0:
            return w, h

    except Exception:
        pass

    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w = int(root.winfo_screenwidth())
        h = int(root.winfo_screenheight())
        root.destroy()

        if w > 0 and h > 0:
            return w, h

    except Exception:
        pass

    return int(default_w), int(default_h)


def create_target_screen_canvas(width, height):
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    canvas[:] = TARGET_SCREEN_BG_COLOR
    return canvas


def safe_destroy_window(window_name):
    try:
        cv2.destroyWindow(window_name)
    except Exception:
        pass


def close_non_target_windows():
    """
    هنگام شروع تست، پنجره‌های کمکی را می‌بندد تا فقط صفحه توپ دیده شود.
    پردازش دوربین همچنان در پس‌زمینه ادامه دارد؛ فقط نمایش پنجره‌ها متوقف می‌شود.
    """
    for name in [
        "Frame",
        "Gaze Info Panel",
        "Gaze Map",
        "Left Eye - Enhanced",
        "Right Eye - Enhanced",
    ]:
        safe_destroy_window(name)


def keep_target_window_front():
    """
    تلاش می‌کند پنجره توپ تمام‌صفحه و روی بقیه پنجره‌ها بماند.
    اگر بعضی قابلیت‌ها در نسخه OpenCV فعال نباشد، بدون خطا رد می‌شود.
    """
    try:
        cv2.setWindowProperty(
            TARGET_SCREEN_WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN
        )
    except Exception:
        pass

    if not TARGET_SCREEN_ALWAYS_ON_TOP:
        return

    try:
        if hasattr(cv2, "WND_PROP_TOPMOST"):
            cv2.setWindowProperty(
                TARGET_SCREEN_WINDOW_NAME,
                cv2.WND_PROP_TOPMOST,
                1
            )
    except Exception:
        pass

    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, TARGET_SCREEN_WINDOW_NAME)

        if hwnd:
            HWND_TOPMOST = -1
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_SHOWWINDOW = 0x0040
            user32.SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW
            )
    except Exception:
        pass



def open_target_window(width, height):
    """
    پنجره توپ را فقط وقتی باز می‌کند که تست شروع شده باشد.
    یعنی قبل از کالیبراسیون و قبل از زدن T هیچ پنجره توپ/بازی باز نمی‌شود.
    """
    try:
        cv2.namedWindow(TARGET_SCREEN_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TARGET_SCREEN_WINDOW_NAME, int(width), int(height))
        cv2.moveWindow(TARGET_SCREEN_WINDOW_NAME, 0, 0)

        if TARGET_SCREEN_FULLSCREEN:
            cv2.setWindowProperty(
                TARGET_SCREEN_WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

        keep_target_window_front()
        return True

    except Exception as e:
        print("[WINDOW ERROR] Could not open target window:", e)
        return False


def draw_target_screen_idle(width, height, text_line):
    canvas = create_target_screen_canvas(width, height)

    cv2.putText(
        canvas,
        "FULL SCREEN BALL TARGET",
        (int(width * 0.05), int(height * 0.10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.25,
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        text_line,
        (int(width * 0.05), int(height * 0.17)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        "Press C on the camera window to calibrate, then press T to start.",
        (int(width * 0.05), int(height * 0.23)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (190, 190, 190),
        2,
        cv2.LINE_AA
    )

    return canvas


def draw_tracking_target_screen(width, height, label, predicted_label=None, step_text=""):
    canvas = create_target_screen_canvas(width, height)
    tx, ty = get_tracking_target_position(label, width, height)

    # خطوط راهنما خیلی کم‌رنگ، برای اینکه جای واقعی نواحی مشخص باشد
    cv2.line(canvas, (width // 2, 0), (width // 2, height), (35, 35, 35), 1, cv2.LINE_AA)
    cv2.line(canvas, (0, height // 2), (width, height // 2), (35, 35, 35), 1, cv2.LINE_AA)

    cv2.circle(
        canvas,
        (tx, ty),
        TRACKING_TARGET_RADIUS,
        TRACKING_TARGET_COLOR,
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        canvas,
        (tx, ty),
        TRACKING_TARGET_RADIUS,
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        f"FOLLOW THE BALL: {str(label).upper()}",
        (int(width * 0.04), int(height * 0.08)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.10,
        (255, 255, 255),
        3,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        f"Expected: {label} | Predicted: {predicted_label}",
        (int(width * 0.04), int(height * 0.14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    if step_text:
        cv2.putText(
            canvas,
            step_text,
            (int(width * 0.04), int(height * 0.20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (180, 180, 180),
            2,
            cv2.LINE_AA
        )

    return canvas, tx, ty


# ============================================================
# Helper functions: Moving ball test + gaze map
# ============================================================
def ensure_output_dir():
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        return True
    except Exception as e:
        print("[OUTPUT ERROR] Could not create output directory:", e)
        return False


def get_label_color(label):
    label = str(label).lower() if label is not None else "unknown"
    return GAZE_LABEL_COLORS.get(label, GAZE_LABEL_COLORS["unknown"])


def get_tracking_target_position(label, W, H):
    label = str(label).lower()

    # این مختصات برای کل صفحه مانیتور استفاده می‌شود.
    # left/right/up/down عمداً نزدیک لبه‌ها هستند تا چشم واقعاً به آن سمت حرکت کند.
    if label == "center":
        return int(W * 0.50), int(H * 0.50)

    if label == "left":
        return int(W * TARGET_SCREEN_MARGIN_X), int(H * 0.50)

    if label == "right":
        return int(W * (1.0 - TARGET_SCREEN_MARGIN_X)), int(H * 0.50)

    if label == "up":
        return int(W * 0.50), int(H * TARGET_SCREEN_MARGIN_Y)

    if label == "down":
        return int(W * 0.50), int(H * (1.0 - TARGET_SCREEN_MARGIN_Y))

    return int(W * 0.50), int(H * 0.50)


def draw_tracking_target(frame, label, W, H):
    tx, ty = get_tracking_target_position(label, W, H)

    cv2.circle(
        frame,
        (tx, ty),
        TRACKING_TARGET_RADIUS,
        TRACKING_TARGET_COLOR,
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (tx, ty),
        TRACKING_TARGET_RADIUS,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        f"Follow: {str(label).upper()}",
        (max(10, tx - 115), max(30, ty - TRACKING_TARGET_RADIUS - 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return tx, ty


def get_tracking_record_expected_predicted(record):
    """
    رکوردهای تست توپ را به expected/predicted تبدیل می‌کند.
    نسخه جدید رکورد را به صورت dict ذخیره می‌کند.
    برای سازگاری با نسخه قبلی، tuple های قدیمی هم پشتیبانی می‌شوند.
    """
    if isinstance(record, dict):
        expected = record.get("expected", "none")
        predicted = record.get("predicted", "none")
    else:
        try:
            expected, predicted = record
        except Exception:
            expected, predicted = "none", "none"

    expected = str(expected).lower() if expected is not None else "none"
    predicted = str(predicted).lower() if predicted is not None else "none"

    return expected, predicted


def majority_vote_prediction(predictions):
    """
    از چند خروجی مدل در طول یک موقعیت توپ، فقط یک خروجی نهایی می‌سازد.
    این باعث می‌شود accuracy براساس تعداد موقعیت‌های توپ حساب شود،
    نه براساس تعداد فریم‌ها.
    """
    valid_predictions = [
        str(p).lower()
        for p in predictions
        if p is not None and str(p).lower() not in ["none", "null", ""]
    ]

    if len(valid_predictions) == 0:
        return "none", {}

    counts = Counter(valid_predictions)
    best_label, _ = counts.most_common(1)[0]

    return best_label, dict(counts)


def make_tracking_target_record(expected_label, predictions, target_x="", target_y=""):
    predicted_label, vote_counts = majority_vote_prediction(predictions)

    return {
        "expected": str(expected_label).lower() if expected_label is not None else "none",
        "predicted": predicted_label,
        "num_frame_votes": len(predictions),
        "vote_counts": vote_counts,
        "target_x": target_x,
        "target_y": target_y,
    }




def get_tracking_target_timing(label):
    """
    زمان تست برای هر هدف.
    center فقط کمی بیشتر زمان می‌گیرد تا چشم فرصت برگشت از جهت قبلی را داشته باشد.
    """
    label = str(label).lower() if label is not None else ""

    if label == "center":
        return float(CENTER_TARGET_HOLD_SECONDS), float(CENTER_TARGET_IGNORE_SECONDS)

    return float(TRACKING_TEST_HOLD_SECONDS), float(TRACKING_TEST_IGNORE_SECONDS)


def detect_center_like_for_tracking_target(feature_row):
    """
    تشخیص center مخصوص امتیازدهی تست توپ.

    این تابع عمداً از detect_center_like اصلی جداست:
    - detect_center_like اصلی روی خروجی live اثر می‌گذارد و باید محافظه‌کار باشد.
    - این تابع فقط وقتی target فعلی center است استفاده می‌شود و فقط روی scoring تست اثر دارد.

    هدف: وقتی چشم واقعاً به مرکز برگشته، اما stable_gaze هنوز چند فریم اثر جهت قبلی را نشان می‌دهد،
    امتیاز center از دست نرود.
    """
    if feature_row is None:
        return False, 0, {}

    delta_mean_x = float(feature_row.get("delta_mean_x", 0.0))
    delta_mean_y = float(feature_row.get("delta_mean_y", 0.0))
    delta_lid_y = float(feature_row.get("delta_lid_y", 0.0))
    delta_eye_open = float(feature_row.get("delta_eye_open", 0.0))

    left_delta_x = float(feature_row.get("left_delta_x", 0.0))
    right_delta_x = float(feature_row.get("right_delta_x", 0.0))
    left_delta_y = float(feature_row.get("left_delta_y", 0.0))
    right_delta_y = float(feature_row.get("right_delta_y", 0.0))

    # اگر فاصله خیلی زیاد باشد، یعنی احتمالاً واقعاً center نیست.
    hard_block = (
        abs(delta_mean_x) > CENTER_TARGET_HARD_BLOCK_MEAN_X
        or abs(delta_mean_y) > CENTER_TARGET_HARD_BLOCK_MEAN_Y
        or abs(left_delta_x) > CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_X
        or abs(right_delta_x) > CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_X
        or abs(left_delta_y) > CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_Y
        or abs(right_delta_y) > CENTER_TARGET_HARD_BLOCK_SINGLE_EYE_Y
    )

    if hard_block:
        return False, 0, {"hard_block": True}

    checks = {
        "mean_x": abs(delta_mean_x) <= CENTER_TARGET_DELTA_MEAN_X_THRESHOLD,
        "mean_y": abs(delta_mean_y) <= CENTER_TARGET_DELTA_MEAN_Y_THRESHOLD,
        "lid_y": abs(delta_lid_y) <= CENTER_TARGET_DELTA_LID_Y_THRESHOLD,
        "eye_open": abs(delta_eye_open) <= CENTER_TARGET_DELTA_EYE_OPEN_THRESHOLD,
        "left_x": abs(left_delta_x) <= CENTER_TARGET_DELTA_SINGLE_EYE_X_THRESHOLD,
        "right_x": abs(right_delta_x) <= CENTER_TARGET_DELTA_SINGLE_EYE_X_THRESHOLD,
        "left_y": abs(left_delta_y) <= CENTER_TARGET_DELTA_SINGLE_EYE_Y_THRESHOLD,
        "right_y": abs(right_delta_y) <= CENTER_TARGET_DELTA_SINGLE_EYE_Y_THRESHOLD,
    }

    center_evidence = sum(1 for ok in checks.values() if ok)

    # برای center تست، mean_x و mean_y باید نزدیک باشند، اما نسبت به live کمی منعطف‌تر است.
    center_like = (
        checks["mean_x"]
        and checks["mean_y"]
        and center_evidence >= CENTER_TARGET_MIN_EVIDENCE
    )

    return center_like, center_evidence, checks


def get_tracking_scoring_prediction(target_label, live_label, raw_label, feature_row):
    """
    خروجی مخصوص scoring تست توپ.

    برای جهت‌های بیرونی، همان live_label را حساب می‌کنیم.
    برای center، اگر ویژگی‌های چشم به مرکز برگشته باشد، center ثبت می‌کنیم
    تا lag چندفریمی stable_gaze باعث خراب شدن center نشود.
    """
    target_label = str(target_label).lower() if target_label is not None else ""
    live_label = str(live_label).lower() if live_label is not None else "none"
    raw_label = str(raw_label).lower() if raw_label is not None else "none"

    if target_label != "center" or not CENTER_TARGET_FEATURE_SCORING_ENABLED:
        return live_label

    # اگر خود مدل live یا raw مرکز را تشخیص داده، همان center را ثبت کن.
    if live_label == "center" or raw_label == "center":
        return "center"

    # اگر live هنوز up/down/left/right است، ولی ویژگی‌ها نزدیک مرکز شده‌اند، برای scoring مرکز حساب کن.
    center_like, center_evidence, _ = detect_center_like_for_tracking_target(feature_row)
    if center_like:
        return "center"

    return live_label

def calculate_tracking_accuracy(samples):
    """
    دقت را براساس هر موقعیت توپ حساب می‌کند، نه هر فریم.
    یعنی اگر توپ یک بار سمت راست رفت و در آن 10 فریم ثبت شد،
    ابتدا از آن 10 فریم رأی‌گیری می‌شود و فقط یک نتیجه برای right حساب می‌شود.
    """
    if len(samples) == 0:
        return "No valid tracking targets."

    total = len(samples)
    correct = 0
    per_label_total = {}
    per_label_correct = {}

    for record in samples:
        expected, predicted = get_tracking_record_expected_predicted(record)

        per_label_total[expected] = per_label_total.get(expected, 0) + 1

        if expected == predicted:
            correct += 1
            per_label_correct[expected] = per_label_correct.get(expected, 0) + 1

    accuracy = correct / total * 100.0
    parts = [f"Overall accuracy: {accuracy:.1f}% ({correct}/{total})"]

    for label in ["center", "left", "right", "up", "down"]:
        if label in per_label_total:
            c = per_label_correct.get(label, 0)
            t = per_label_total[label]
            parts.append(f"{label}: {c}/{t}")

    return " | ".join(parts)


def create_blank_gaze_map(width=GAZE_MAP_WIDTH, height=GAZE_MAP_HEIGHT):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)

    # grid
    for x in [int(width * 0.25), int(width * 0.50), int(width * 0.75)]:
        cv2.line(canvas, (x, 0), (x, height), (55, 55, 55), 1, cv2.LINE_AA)

    for y in [int(height * 0.25), int(height * 0.50), int(height * 0.75)]:
        cv2.line(canvas, (0, y), (width, y), (55, 55, 55), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (1, 1), (width - 2, height - 2), (90, 90, 90), 1, cv2.LINE_AA)

    cv2.putText(canvas, "UP", (width // 2 - 18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "DOWN", (width // 2 - 35, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "LEFT", (14, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RIGHT", (width - 78, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, "CENTER", (width // 2 - 42, height // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1, cv2.LINE_AA)

    return canvas


def map_mean_to_screen(mean_x, mean_y, width, height):
    mx = float(np.clip(mean_x, 0.0, 1.0))
    my = float(np.clip(mean_y, 0.0, 1.0))

    mapped_x = int(mx * (width - 1))
    mapped_y = int(my * (height - 1))

    return mapped_x, mapped_y


def add_gaze_point_to_canvas(canvas, x, y, label, radius=GAZE_POINT_RADIUS):
    color = get_label_color(label)

    cv2.circle(
        canvas,
        (int(x), int(y)),
        int(radius),
        color,
        -1,
        cv2.LINE_AA
    )


def make_gaze_sample(
    timestamp,
    stable_gaze,
    raw_gaze,
    confidence,
    mean_x,
    mean_y,
    mapped_x,
    mapped_y,
    map_x,
    map_y,
    tracking_target_label="",
    tracking_target_x="",
    tracking_target_y=""
):
    return {
        "timestamp": float(timestamp),
        "stable_gaze": str(stable_gaze) if stable_gaze is not None else "None",
        "raw_gaze": str(raw_gaze) if raw_gaze is not None else "None",
        "confidence": float(confidence),
        "mean_x": float(mean_x),
        "mean_y": float(mean_y),
        "mapped_x": int(mapped_x),
        "mapped_y": int(mapped_y),
        "map_x": int(map_x),
        "map_y": int(map_y),
        "tracking_target_label": str(tracking_target_label),
        "tracking_target_x": tracking_target_x,
        "tracking_target_y": tracking_target_y,
    }


def build_gaze_points_map(samples, width=GAZE_MAP_WIDTH, height=GAZE_MAP_HEIGHT):
    canvas = create_blank_gaze_map(width, height)

    for row in samples:
        add_gaze_point_to_canvas(
            canvas,
            int(row["map_x"]),
            int(row["map_y"]),
            row.get("stable_gaze", "unknown"),
            GAZE_POINT_RADIUS
        )

    cv2.putText(
        canvas,
        f"Gaze samples: {len(samples)}",
        (18, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return canvas


def build_gaze_heatmap(samples, width=GAZE_MAP_WIDTH, height=GAZE_MAP_HEIGHT):
    heat = np.zeros((height, width), dtype=np.float32)

    for row in samples:
        x = int(np.clip(row["map_x"], 0, width - 1))
        y = int(np.clip(row["map_y"], 0, height - 1))
        heat[y, x] += 1.0

    if np.max(heat) <= 0:
        return create_blank_gaze_map(width, height)

    heat = cv2.GaussianBlur(heat, (0, 0), 18)
    heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX)
    heat_uint8 = heat_norm.astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)

    base = create_blank_gaze_map(width, height)
    out = cv2.addWeighted(base, 0.35, heat_color, 0.65, 0)

    cv2.putText(
        out,
        f"Gaze heatmap | samples: {len(samples)}",
        (18, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return out


def make_gaze_distribution_text(samples):
    if len(samples) == 0:
        return "No gaze samples recorded."

    labels = [str(row.get("stable_gaze", "None")) for row in samples]
    counts = Counter(labels)
    total = len(labels)

    parts = []
    for label, count in counts.most_common():
        percent = count / total * 100.0
        parts.append(f"{label}: {count}/{total} ({percent:.1f}%)")

    return " | ".join(parts)



# ============================================================
# Helper functions: charts and visual analytics
# ============================================================
def _matplotlib_ready(chart_name):
    if not SAVE_ANALYSIS_CHARTS:
        return False

    if not MATPLOTLIB_AVAILABLE or plt is None:
        print(f"[CHART WARNING] Matplotlib not available. Skipped {chart_name}.")
        return False

    return True


def _normalize_label(label):
    label = str(label).lower() if label is not None else "none"
    if label in ["none", "null", "", "nan"]:
        return "none"
    return label


def _bgr_to_rgb01(color_bgr):
    b, g, r = color_bgr
    return (r / 255.0, g / 255.0, b / 255.0)


def _label_color_rgb(label):
    label = _normalize_label(label)
    return _bgr_to_rgb01(get_label_color(label))


def save_gaze_direction_bar_chart(samples):
    """
    نمودار ستونی درصد جهت‌های نگاه.
    از stable_gaze نمونه‌های ذخیره‌شده استفاده می‌کند.
    """
    if not _matplotlib_ready("gaze direction bar chart"):
        return

    if len(samples) == 0:
        print("[CHART INFO] No gaze samples for bar chart.")
        return

    labels_order = ["center", "left", "right", "up", "down"]
    labels = [_normalize_label(row.get("stable_gaze", "none")) for row in samples]
    counts = Counter(labels)
    total = max(1, len(labels))
    percentages = [counts.get(label, 0) / total * 100.0 for label in labels_order]

    try:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
        bars = ax.bar(labels_order, percentages)
        ax.set_title("Gaze direction distribution")
        ax.set_xlabel("Gaze direction")
        ax.set_ylabel("Percent of recorded samples (%)")
        ax.set_ylim(0, max(100, max(percentages) + 10))
        ax.grid(axis="y", alpha=0.25)

        for bar, percent in zip(bars, percentages):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{percent:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(GAZE_BAR_CHART_PATH, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Gaze bar chart: {GAZE_BAR_CHART_PATH}")
    except Exception as e:
        print("[CHART ERROR] Could not save gaze bar chart:", e)


def save_gaze_scatter_plot(samples):
    """
    Scatter plot نقاط نگاه روی صفحه/نقشه.
    هر نقطه از map_x و map_y ساخته می‌شود و رنگ آن بر اساس stable_gaze است.
    """
    if not _matplotlib_ready("gaze scatter plot"):
        return

    if len(samples) == 0:
        print("[CHART INFO] No gaze samples for scatter plot.")
        return

    labels_order = ["center", "left", "right", "up", "down"]

    try:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=140)

        for label in labels_order:
            xs = [int(row.get("map_x", 0)) for row in samples if _normalize_label(row.get("stable_gaze", "none")) == label]
            ys = [int(row.get("map_y", 0)) for row in samples if _normalize_label(row.get("stable_gaze", "none")) == label]
            if len(xs) > 0:
                ax.scatter(xs, ys, s=14, alpha=0.65, label=label, color=_label_color_rgb(label))

        ax.set_title("Gaze scatter plot")
        ax.set_xlabel("Horizontal gaze map position")
        ax.set_ylabel("Vertical gaze map position")
        ax.set_xlim(0, GAZE_MAP_WIDTH)
        ax.set_ylim(GAZE_MAP_HEIGHT, 0)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(GAZE_SCATTER_PLOT_PATH, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Gaze scatter plot: {GAZE_SCATTER_PLOT_PATH}")
    except Exception as e:
        print("[CHART ERROR] Could not save gaze scatter plot:", e)


def save_gaze_timeline_plot(samples):
    """
    Line plot تغییر جهت نگاه در طول زمان.
    اگر target label در زمان تست توپ ثبت شده باشد، مسیر هدف هم کنار خروجی مدل رسم می‌شود.
    """
    if not _matplotlib_ready("gaze timeline plot"):
        return

    if len(samples) == 0:
        print("[CHART INFO] No gaze samples for timeline plot.")
        return

    label_to_y = {
        "center": 0,
        "left": 1,
        "right": 2,
        "up": 3,
        "down": 4,
    }
    y_to_label = ["center", "left", "right", "up", "down"]

    try:
        valid_rows = [row for row in samples if _normalize_label(row.get("stable_gaze", "none")) in label_to_y]
        if len(valid_rows) == 0:
            print("[CHART INFO] No valid labels for timeline plot.")
            return

        t0 = float(valid_rows[0].get("timestamp", 0.0))
        times = [float(row.get("timestamp", t0)) - t0 for row in valid_rows]
        gaze_y = [label_to_y[_normalize_label(row.get("stable_gaze", "none"))] for row in valid_rows]

        target_rows = [
            row for row in valid_rows
            if _normalize_label(row.get("tracking_target_label", "")) in label_to_y
        ]
        target_times = [float(row.get("timestamp", t0)) - t0 for row in target_rows]
        target_y = [label_to_y[_normalize_label(row.get("tracking_target_label", ""))] for row in target_rows]

        fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
        ax.step(times, gaze_y, where="post", label="Predicted gaze")

        if len(target_rows) > 0:
            ax.step(target_times, target_y, where="post", linestyle="--", label="Target direction")

        ax.set_title("Gaze direction over time")
        ax.set_xlabel("Time from first recorded sample (seconds)")
        ax.set_ylabel("Direction")
        ax.set_yticks(list(range(len(y_to_label))))
        ax.set_yticklabels(y_to_label)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(GAZE_TIMELINE_PLOT_PATH, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Gaze timeline plot: {GAZE_TIMELINE_PLOT_PATH}")
    except Exception as e:
        print("[CHART ERROR] Could not save gaze timeline plot:", e)


def save_tracking_confusion_matrix(tracking_samples):
    """
    Confusion matrix تست توپ: expected در محور عمودی و predicted در محور افقی.
    """
    if not _matplotlib_ready("tracking confusion matrix"):
        return

    if len(tracking_samples) == 0:
        print("[CHART INFO] No tracking samples for confusion matrix.")
        return

    base_labels = ["center", "left", "right", "up", "down"]
    labels = list(base_labels)

    for record in tracking_samples:
        expected, predicted = get_tracking_record_expected_predicted(record)
        if expected not in labels:
            labels.append(expected)
        if predicted not in labels:
            labels.append(predicted)

    label_to_idx = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int32)

    for record in tracking_samples:
        expected, predicted = get_tracking_record_expected_predicted(record)
        matrix[label_to_idx[expected], label_to_idx[predicted]] += 1

    try:
        fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
        im = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_title("Tracking test confusion matrix")
        ax.set_xlabel("Predicted gaze")
        ax.set_ylabel("Expected target")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)

        threshold = matrix.max() / 2.0 if matrix.max() > 0 else 0.0
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                text_color = "white" if matrix[i, j] > threshold else "black"
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=text_color)

        fig.tight_layout()
        fig.savefig(TRACKING_CONFUSION_MATRIX_PATH, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Tracking confusion matrix: {TRACKING_CONFUSION_MATRIX_PATH}")
    except Exception as e:
        print("[CHART ERROR] Could not save tracking confusion matrix:", e)


def save_analysis_charts(gaze_samples, tracking_samples):
    """
    همه نمودارهای تحلیلی را در OUTPUT_DIR ذخیره می‌کند.
    """
    save_gaze_direction_bar_chart(gaze_samples)
    save_gaze_scatter_plot(gaze_samples)
    save_gaze_timeline_plot(gaze_samples)
    save_tracking_confusion_matrix(tracking_samples)

def save_gaze_outputs(gaze_samples, tracking_samples):
    if not ensure_output_dir():
        return

    if len(gaze_samples) > 0:
        try:
            df = pd.DataFrame(gaze_samples)
            df.to_csv(GAZE_LOG_CSV_PATH, index=False, encoding="utf-8-sig")
            print(f"[SAVED] Gaze CSV: {GAZE_LOG_CSV_PATH}")
        except Exception as e:
            print("[SAVE ERROR] Could not save gaze CSV:", e)

        try:
            points_map = build_gaze_points_map(gaze_samples)
            cv2.imwrite(GAZE_MAP_IMAGE_PATH, points_map)
            print(f"[SAVED] Gaze map: {GAZE_MAP_IMAGE_PATH}")
        except Exception as e:
            print("[SAVE ERROR] Could not save gaze map:", e)

        try:
            heatmap = build_gaze_heatmap(gaze_samples)
            cv2.imwrite(GAZE_HEATMAP_IMAGE_PATH, heatmap)
            print(f"[SAVED] Gaze heatmap: {GAZE_HEATMAP_IMAGE_PATH}")
        except Exception as e:
            print("[SAVE ERROR] Could not save gaze heatmap:", e)

        try:
            save_analysis_charts(gaze_samples, tracking_samples)
        except Exception as e:
            print("[SAVE ERROR] Could not save analysis charts:", e)

    else:
        print("[INFO] No gaze samples to save.")
        try:
            save_tracking_confusion_matrix(tracking_samples)
        except Exception as e:
            print("[SAVE ERROR] Could not save confusion matrix:", e)

    try:
        tracking_summary = calculate_tracking_accuracy(tracking_samples)
        gaze_distribution = make_gaze_distribution_text(gaze_samples)

        with open(TRACKING_REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("Tracking test report\n")
            f.write("====================\n\n")
            f.write(tracking_summary + "\n\n")

            f.write("Target-level details\n")
            f.write("--------------------\n")
            if len(tracking_samples) == 0:
                f.write("No target-level records.\n")
            else:
                for i, record in enumerate(tracking_samples, start=1):
                    expected, predicted = get_tracking_record_expected_predicted(record)
                    if isinstance(record, dict):
                        votes = record.get("num_frame_votes", "")
                        vote_counts = record.get("vote_counts", {})
                        target_x = record.get("target_x", "")
                        target_y = record.get("target_y", "")
                    else:
                        votes = ""
                        vote_counts = {}
                        target_x = ""
                        target_y = ""

                    f.write(
                        f"{i}. expected={expected}, predicted={predicted}, "
                        f"frame_votes={votes}, target=({target_x},{target_y}), "
                        f"vote_counts={vote_counts}\n"
                    )

            f.write("\nGaze distribution\n")
            f.write("-----------------\n")
            f.write(gaze_distribution + "\n")

        print(f"[SAVED] Report: {TRACKING_REPORT_PATH}")

    except Exception as e:
        print("[SAVE ERROR] Could not save report:", e)


# ============================================================
# MediaPipe FaceMesh
# ============================================================
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE_IDXS = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]

RIGHT_EYE_IDXS = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]

LEFT_IRIS = [469, 470, 471, 472]
RIGHT_IRIS = [474, 475, 476, 477]

LEFT_UPPER_LID = [159, 158, 160]
LEFT_LOWER_LID = [145, 153, 144]

RIGHT_UPPER_LID = [386, 385, 387]
RIGHT_LOWER_LID = [374, 380, 373]

LEFT_OUTER_CORNER = 33
LEFT_INNER_CORNER = 133

RIGHT_INNER_CORNER = 362
RIGHT_OUTER_CORNER = 263

CENTER_KEYS = [
    "mean_x",
    "mean_y",
    "mean_lid_y",
    "mean_eye_open",
    "left_rel_x",
    "left_rel_y",
    "right_rel_x",
    "right_rel_y",
    "left_lid_y",
    "right_lid_y",
    "left_eye_open",
    "right_eye_open"
]

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    static_image_mode=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.7
)


# ============================================================
# Webcam
# ============================================================
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# اندازه مانیتور برای پنجره توپ تمام‌صفحه
# خود پنجره توپ اینجا باز نمی‌شود.
# ابتدا کاربر با پنجره دوربین کالیبره می‌کند؛ فقط بعد از زدن T پنجره توپ باز می‌شود.
target_screen_width, target_screen_height = get_primary_screen_size()
target_window_created = False

print(f"[INFO] Target screen size: {target_screen_width}x{target_screen_height}")
print("[INFO] Target window will open only after calibration and pressing T.")

last_print = 0
last_glasses_time = 0
last_glasses_prob = None
last_glasses_label = "Unknown"
last_glasses_conf = 0.0

center_calibrated = False
calibrating_center = False
calibration_start_time = 0
calibration_samples = []
center_values = None

feature_history = deque(maxlen=STABLE_WINDOW)
prediction_history = deque(maxlen=GAZE_HISTORY_LEN)

stable_gaze = None
raw_feature_smooth_state = None

smooth_face_box = None
smooth_left_feature_box = None
smooth_right_feature_box = None
smooth_left_display_box = None
smooth_right_display_box = None

smooth_left_pupil = None
smooth_right_pupil = None

last_raw_gaze = "-"
last_conf = 0.0

last_up_evidence = 0
last_up_prob = 0.0

last_down_evidence = 0
last_down_prob = 0.0

last_center_prob = 0.0


# وضعیت تست توپ متحرک
tracking_test_running = False
tracking_test_index = 0
tracking_test_start_time = 0.0
tracking_test_samples = []
tracking_current_predictions = []
tracking_test_summary = "Press T to start moving-ball test after calibration."

# وضعیت نقشه نگاه
last_gaze_record_time = 0.0
gaze_samples = []
gaze_map_canvas = create_blank_gaze_map()
last_mapped_x = None
last_mapped_y = None
last_map_x = None
last_map_y = None
outputs_saved_once = False

print("[INFO] Press Q to quit and auto-save outputs.")
print("[INFO] Press C while looking CENTER to calibrate.")
print("[INFO] Press R to reset calibration.")
print("[INFO] Press T to start the moving-ball tracking test after calibration.")
print("[INFO] Press M to clear gaze map.")
print("[INFO] Press S to save gaze outputs and charts manually.")
print("[INFO] This version includes center-safe ultra-fast gaze and the moving-ball test.")


# ============================================================
# Main loop
# ============================================================
while True:
    ret, frame = cap.read()

    if not ret:
        break

    now = time.time()
    H, W = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)

    gaze_ready = False
    is_stable = False
    rel_std = 999.0
    lid_std = 999.0
    open_std = 999.0

    # همه متن‌ها داخل پنجره جدا نمایش داده می‌شوند.
    panel_gaze_text = "Gaze: waiting"
    panel_gaze_color = (0, 255, 255)
    panel_stable_text = "NOT STABLE"
    panel_stable_color = (0, 0, 255)
    panel_mean_text = "Mean=(-,-)  Lid=-  Open=-"
    panel_std_text = "std: rel=-  lid=-  open=-"
    panel_extra_text = ""
    panel_helper_text = "UP: p=- ev=-  CENTER: p=-  DOWN: p=- ev=-"


    current_mean_x = None
    current_mean_y = None
    current_mapped_x = None
    current_mapped_y = None
    current_frame_x = None
    current_frame_y = None
    current_map_x = None
    current_map_y = None
    current_feature_row = None

    active_tracking_label = ""
    active_tracking_x = ""
    active_tracking_y = ""

    if tracking_test_running and tracking_test_index < len(tracking_test_sequence):
        active_tracking_label = tracking_test_sequence[tracking_test_index]
        active_tracking_x, active_tracking_y = get_tracking_target_position(
            active_tracking_label,
            target_screen_width,
            target_screen_height
        )

    if res.multi_face_landmarks:
        lms = res.multi_face_landmarks[0].landmark

        fx1, fy1, fx2, fy2 = face_bbox_from_facemesh(
            lms,
            W,
            H,
            pad=0.12
        )

        if valid_box(fx1, fy1, fx2, fy2):
            face_crop = frame[fy1:fy2, fx1:fx2]

            smooth_face_box = smooth_box(
                smooth_face_box,
                (fx1, fy1, fx2, fy2),
                BOX_SMOOTHING
            )

            sfx1, sfy1, sfx2, sfy2 = smooth_face_box

            if face_crop is not None and face_crop.size > 0:
                if now - last_glasses_time >= GLASSES_PRED_INTERVAL:
                    try:
                        inp = preprocess_face(face_crop)
                        p = float(glasses_model.predict(inp, verbose=0)[0][0])

                        if last_glasses_prob is None:
                            last_glasses_prob = p
                        else:
                            last_glasses_prob = (
                                GLASSES_SMOOTHING * last_glasses_prob
                                + (1.0 - GLASSES_SMOOTHING) * p
                            )

                        if last_glasses_prob >= GLASSES_THRESHOLD:
                            last_glasses_label = "Glasses"
                            last_glasses_conf = last_glasses_prob
                        else:
                            last_glasses_label = "No Glasses"
                            last_glasses_conf = 1.0 - last_glasses_prob

                        last_glasses_time = now

                    except Exception as e:
                        last_glasses_label = "Glasses Error"
                        last_glasses_conf = 0.0
                        print("[Glasses ERROR]", e)

            draw_quality_box(
                frame,
                sfx1,
                sfy1,
                sfx2,
                sfy2,
                FACE_BOX_COLOR,
                FACE_BOX_THICKNESS
            )

            cv2.putText(
                frame,
                f"{last_glasses_label} ({last_glasses_conf * 100:.1f}%)",
                (sfx1, max(25, sfy1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                FACE_BOX_COLOR,
                2,
                cv2.LINE_AA
            )

        if (not REQUIRE_GLASSES_FOR_GAZE) or last_glasses_label == "Glasses":
            left_px_raw, left_py_raw = iris_center(lms, LEFT_IRIS, W, H)
            right_px_raw, right_py_raw = iris_center(lms, RIGHT_IRIS, W, H)

            smooth_left_pupil = smooth_point(
                smooth_left_pupil,
                (left_px_raw, left_py_raw),
                PUPIL_SMOOTHING
            )

            smooth_right_pupil = smooth_point(
                smooth_right_pupil,
                (right_px_raw, right_py_raw),
                PUPIL_SMOOTHING
            )

            left_px, left_py = smooth_left_pupil
            right_px, right_py = smooth_right_pupil

            lx1, ly1, lx2, ly2 = bbox_from_landmarks(
                lms,
                LEFT_EYE_IDXS,
                W,
                H,
                pad=FEATURE_EYE_PAD
            )

            rx1, ry1, rx2, ry2 = bbox_from_landmarks(
                lms,
                RIGHT_EYE_IDXS,
                W,
                H,
                pad=FEATURE_EYE_PAD
            )

            dlx1, dly1, dlx2, dly2 = bbox_from_landmarks(
                lms,
                LEFT_EYE_IDXS,
                W,
                H,
                pad=DISPLAY_EYE_PAD
            )

            drx1, dry1, drx2, dry2 = bbox_from_landmarks(
                lms,
                RIGHT_EYE_IDXS,
                W,
                H,
                pad=DISPLAY_EYE_PAD
            )

            if valid_box(lx1, ly1, lx2, ly2) and valid_box(rx1, ry1, rx2, ry2):
                gaze_ready = True

                smooth_left_feature_box = smooth_box(
                    smooth_left_feature_box,
                    (lx1, ly1, lx2, ly2),
                    BOX_SMOOTHING
                )

                smooth_right_feature_box = smooth_box(
                    smooth_right_feature_box,
                    (rx1, ry1, rx2, ry2),
                    BOX_SMOOTHING
                )

                smooth_left_display_box = smooth_box(
                    smooth_left_display_box,
                    (dlx1, dly1, dlx2, dly2),
                    BOX_SMOOTHING
                )

                smooth_right_display_box = smooth_box(
                    smooth_right_display_box,
                    (drx1, dry1, drx2, dry2),
                    BOX_SMOOTHING
                )

                flx1, fly1, flx2, fly2 = smooth_left_feature_box
                frx1, fry1, frx2, fry2 = smooth_right_feature_box

                left_rel_x = (left_px - flx1) / max(1, flx2 - flx1)
                left_rel_y = (left_py - fly1) / max(1, fly2 - fly1)

                right_rel_x = (right_px - frx1) / max(1, frx2 - frx1)
                right_rel_y = (right_py - fry1) / max(1, fry2 - fry1)

                left_rel_x = float(np.clip(left_rel_x, 0, 1))
                left_rel_y = float(np.clip(left_rel_y, 0, 1))
                right_rel_x = float(np.clip(right_rel_x, 0, 1))
                right_rel_y = float(np.clip(right_rel_y, 0, 1))

                mean_x = (left_rel_x + right_rel_x) / 2.0
                mean_y = (left_rel_y + right_rel_y) / 2.0

                left_lid_y = iris_lid_vertical_ratio(
                    lms,
                    LEFT_IRIS,
                    LEFT_UPPER_LID,
                    LEFT_LOWER_LID,
                    H
                )

                right_lid_y = iris_lid_vertical_ratio(
                    lms,
                    RIGHT_IRIS,
                    RIGHT_UPPER_LID,
                    RIGHT_LOWER_LID,
                    H
                )

                mean_lid_y = (left_lid_y + right_lid_y) / 2.0

                left_eye_open = eye_open_ratio(
                    lms,
                    LEFT_OUTER_CORNER,
                    LEFT_INNER_CORNER,
                    LEFT_UPPER_LID,
                    LEFT_LOWER_LID,
                    W,
                    H
                )

                right_eye_open = eye_open_ratio(
                    lms,
                    RIGHT_INNER_CORNER,
                    RIGHT_OUTER_CORNER,
                    RIGHT_UPPER_LID,
                    RIGHT_LOWER_LID,
                    W,
                    H
                )

                mean_eye_open = (left_eye_open + right_eye_open) / 2.0

                raw_features = {
                    "left_rel_x": left_rel_x,
                    "left_rel_y": left_rel_y,
                    "right_rel_x": right_rel_x,
                    "right_rel_y": right_rel_y,
                    "mean_x": mean_x,
                    "mean_y": mean_y,
                    "left_lid_y": left_lid_y,
                    "right_lid_y": right_lid_y,
                    "mean_lid_y": mean_lid_y,
                    "left_eye_open": left_eye_open,
                    "right_eye_open": right_eye_open,
                    "mean_eye_open": mean_eye_open,
                }

                raw_feature_smooth_state = smooth_feature_dict(
                    raw_feature_smooth_state,
                    raw_features,
                    FEATURE_SMOOTHING
                )

                f = raw_feature_smooth_state

                feature_history.append([
                    f["mean_x"],
                    f["mean_y"],
                    f["mean_lid_y"],
                    f["left_rel_x"],
                    f["left_rel_y"],
                    f["right_rel_x"],
                    f["right_rel_y"],
                    f["left_lid_y"],
                    f["right_lid_y"],
                    f["left_eye_open"],
                    f["right_eye_open"]
                ])

                is_stable, rel_std, lid_std, open_std = compute_stability(feature_history)

                if calibrating_center:
                    elapsed_calib = now - calibration_start_time

                    if is_stable:
                        calibration_samples.append([f[k] for k in CENTER_KEYS])

                    panel_extra_text = (
                        f"Calibrating center... "
                        f"{max(0, CALIBRATION_SECONDS - elapsed_calib):.1f}s "
                        f"| Stable samples: {len(calibration_samples)}"
                    )

                    if elapsed_calib >= CALIBRATION_SECONDS:
                        if len(calibration_samples) >= CALIBRATION_MIN_SAMPLES:
                            arr = np.array(calibration_samples, dtype=np.float32)
                            medians = np.median(arr, axis=0)

                            center_values = {
                                key: float(value)
                                for key, value in zip(CENTER_KEYS, medians)
                            }

                            center_calibrated = True
                            calibrating_center = False
                            calibration_samples = []
                            prediction_history.clear()
                            stable_gaze = None

                            print("[CALIBRATION DONE]")
                            for key in CENTER_KEYS:
                                print(f"{key}: {center_values[key]:.5f}")

                        else:
                            center_calibrated = False
                            calibrating_center = False
                            calibration_samples = []

                            print("[CALIBRATION FAILED] Not enough stable samples. Try again.")

                if center_calibrated and not calibrating_center:
                    feature_row = make_feature_row(f, center_values)
                    current_feature_row = feature_row

                    try:
                        (
                            stable_gaze,
                            raw_gaze,
                            gaze_conf,
                            up_evidence,
                            up_prob,
                            center_prob,
                            down_evidence,
                            down_prob
                        ) = predict_gaze(
                            feature_row,
                            stable_gaze,
                            prediction_history
                        )

                        last_raw_gaze = raw_gaze
                        last_conf = gaze_conf

                        last_up_evidence = up_evidence
                        last_up_prob = up_prob

                        last_down_evidence = down_evidence
                        last_down_prob = down_prob

                        last_center_prob = center_prob

                        gaze_text = (
                            f"Gaze: {stable_gaze}  "
                            f"raw={raw_gaze}  "
                            f"conf={gaze_conf * 100:.1f}%"
                        )

                        gaze_color = (0, 255, 255)

                    except Exception as e:
                        gaze_text = "Gaze prediction error"
                        gaze_color = (0, 0, 255)
                        print("[GAZE ERROR]", e)

                elif not calibrating_center:
                    gaze_text = "Look CENTER and press C"
                    gaze_color = (0, 0, 255)

                else:
                    gaze_text = "Calibrating..."
                    gaze_color = (0, 255, 255)

                stable_text = "STABLE" if is_stable else "NOT STABLE"
                stable_color = (0, 255, 0) if is_stable else (0, 0, 255)

                panel_gaze_text = gaze_text
                panel_gaze_color = gaze_color

                panel_stable_text = stable_text
                panel_stable_color = stable_color

                panel_mean_text = (
                    f"Mean=({f['mean_x']:.2f},{f['mean_y']:.2f})  "
                    f"Lid={f['mean_lid_y']:.2f}  "
                    f"Open={f['mean_eye_open']:.2f}"
                )

                panel_std_text = (
                    f"std: rel={rel_std:.4f}  "
                    f"lid={lid_std:.4f}  "
                    f"open={open_std:.4f}"
                )

                panel_helper_text = (
                    f"UP: p={last_up_prob:.2f} ev={last_up_evidence}  "
                    f"CENTER: p={last_center_prob:.2f}  "
                    f"DOWN: p={last_down_prob:.2f} ev={last_down_evidence}"
                )


                # ============================================================
                # ثبت نقطه نگاه روی نقشه
                # ============================================================
                current_mean_x = f["mean_x"]
                current_mean_y = f["mean_y"]

                # mapped_x و mapped_y حالا بر اساس اندازه کل مانیتور ذخیره می‌شوند،
                # نه اندازه فریم وبکم.
                current_mapped_x, current_mapped_y = map_mean_to_screen(
                    current_mean_x,
                    current_mean_y,
                    target_screen_width,
                    target_screen_height
                )

                # برای نمایش نقطه روی پنجره وبکم، یک نگاشت جدا با اندازه فریم دوربین داریم.
                current_frame_x, current_frame_y = map_mean_to_screen(
                    current_mean_x,
                    current_mean_y,
                    W,
                    H
                )

                current_map_x, current_map_y = map_mean_to_screen(
                    current_mean_x,
                    current_mean_y,
                    GAZE_MAP_WIDTH,
                    GAZE_MAP_HEIGHT
                )

                if (
                    center_calibrated
                    and not calibrating_center
                    and stable_gaze is not None
                    and last_raw_gaze != "-"
                    and last_conf >= GAZE_POINT_CONF_THRESHOLD
                    and now - last_gaze_record_time >= GAZE_RECORD_INTERVAL
                ):
                    sample = make_gaze_sample(
                        timestamp=now,
                        stable_gaze=stable_gaze,
                        raw_gaze=last_raw_gaze,
                        confidence=last_conf,
                        mean_x=current_mean_x,
                        mean_y=current_mean_y,
                        mapped_x=current_mapped_x,
                        mapped_y=current_mapped_y,
                        map_x=current_map_x,
                        map_y=current_map_y,
                        tracking_target_label=active_tracking_label,
                        tracking_target_x=active_tracking_x,
                        tracking_target_y=active_tracking_y
                    )

                    gaze_samples.append(sample)
                    add_gaze_point_to_canvas(
                        gaze_map_canvas,
                        current_map_x,
                        current_map_y,
                        stable_gaze
                    )

                    last_gaze_record_time = now
                    last_mapped_x = current_mapped_x
                    last_mapped_y = current_mapped_y
                    last_map_x = current_map_x
                    last_map_y = current_map_y

                draw_quality_circle(
                    frame,
                    left_px,
                    left_py,
                    PUPIL_RADIUS,
                    PUPIL_COLOR,
                    -1
                )

                draw_quality_circle(
                    frame,
                    right_px,
                    right_py,
                    PUPIL_RADIUS,
                    PUPIL_COLOR,
                    -1
                )

                left_iris_points = np.array(
                    [(lms[i].x * W, lms[i].y * H) for i in LEFT_IRIS],
                    dtype=np.float32
                )

                right_iris_points = np.array(
                    [(lms[i].x * W, lms[i].y * H) for i in RIGHT_IRIS],
                    dtype=np.float32
                )

                lc, lr = cv2.minEnclosingCircle(left_iris_points)
                rc, rr = cv2.minEnclosingCircle(right_iris_points)

                draw_quality_circle(
                    frame,
                    lc[0],
                    lc[1],
                    int(lr),
                    IRIS_RING_COLOR,
                    IRIS_RING_THICKNESS
                )

                draw_quality_circle(
                    frame,
                    rc[0],
                    rc[1],
                    int(rr),
                    IRIS_RING_COLOR,
                    IRIS_RING_THICKNESS
                )

                if smooth_left_feature_box is not None:
                    slx1, sly1, slx2, sly2 = smooth_left_feature_box

                    draw_quality_box(
                        frame,
                        slx1,
                        sly1,
                        slx2,
                        sly2,
                        EYE_BOX_COLOR,
                        EYE_BOX_THICKNESS
                    )

                if smooth_right_feature_box is not None:
                    srx1, sry1, srx2, sry2 = smooth_right_feature_box

                    draw_quality_box(
                        frame,
                        srx1,
                        sry1,
                        srx2,
                        sry2,
                        EYE_BOX_COLOR,
                        EYE_BOX_THICKNESS
                    )

                if now - last_print >= 1:
                    last_print = now

                    print(
                        f"[LIVE] stable_gaze={stable_gaze} | "
                        f"raw={last_raw_gaze} | "
                        f"conf={last_conf:.2f} | "
                        f"up_prob={last_up_prob:.2f} | "
                        f"center_prob={last_center_prob:.2f} | "
                        f"down_prob={last_down_prob:.2f} | "
                        f"up_evidence={last_up_evidence} | "
                        f"down_evidence={last_down_evidence} | "
                        f"stable={is_stable}"
                    )

                if SHOW_EYE_WINDOWS and (not tracking_test_running or not SHOW_ONLY_TARGET_DURING_TEST):
                    if smooth_left_display_box is not None:
                        dlx1, dly1, dlx2, dly2 = smooth_left_display_box

                        if valid_box(dlx1, dly1, dlx2, dly2):
                            left_eye = frame[dly1:dly2, dlx1:dlx2]
                            left_big = upscale_eye(left_eye, (320, 320))

                            if left_big is not None:
                                cv2.imshow("Left Eye - Enhanced", left_big)

                    if smooth_right_display_box is not None:
                        drx1, dry1, drx2, dry2 = smooth_right_display_box

                        if valid_box(drx1, dry1, drx2, dry2):
                            right_eye = frame[dry1:dry2, drx1:drx2]
                            right_big = upscale_eye(right_eye, (320, 320))

                            if right_big is not None:
                                cv2.imshow("Right Eye - Enhanced", right_big)

        else:
            feature_history.clear()
            prediction_history.clear()
            panel_extra_text = "Gaze paused: glasses not detected"

    else:
        feature_history.clear()
        prediction_history.clear()
        panel_extra_text = "No face detected"


    # ============================================================
    # وضعیت پایین پنجره اطلاعات
    # ============================================================
    if calibrating_center:
        status_text = "Calibrating CENTER..."
        status_color = (0, 255, 255)

    elif not center_calibrated:
        status_text = "Calibration needed: look center and press C"
        status_color = (0, 0, 255)

    elif not gaze_ready:
        status_text = "Waiting for gaze..."
        status_color = (0, 0, 255)

    elif not is_stable:
        status_text = "Waiting stable..."
        status_color = (0, 0, 255)

    else:
        status_text = "Prediction active"
        status_color = (0, 255, 0)


    # ============================================================
    # پنجره جدا برای اطلاعات
    # ============================================================
    info_panel = np.zeros((260, 760, 3), dtype=np.uint8)

    cv2.putText(
        info_panel,
        panel_gaze_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        panel_gaze_color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        info_panel,
        panel_stable_text,
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        panel_stable_color,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        info_panel,
        panel_mean_text,
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        info_panel,
        panel_std_text,
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        info_panel,
        panel_helper_text,
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 180, 0),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        info_panel,
        status_text,
        (20, 195),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        status_color,
        2,
        cv2.LINE_AA
    )

    if panel_extra_text:
        cv2.putText(
            info_panel,
            panel_extra_text,
            (20, 222),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        info_panel,
        "C=calibrate   T=test   S=save charts   M=clear   R=reset   Q=quit",
        (20, 248),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )


    # ============================================================
    # تست توپ متحرک: توپ در پنجره جدا و تمام‌صفحه حرکت می‌کند
    # ============================================================
    target_screen_frame = None

    if tracking_test_running and tracking_test_index < len(tracking_test_sequence):
        current_target_label = tracking_test_sequence[tracking_test_index]
        elapsed_target = now - tracking_test_start_time

        current_hold_seconds, current_ignore_seconds = get_tracking_target_timing(current_target_label)

        target_screen_frame, target_x, target_y = draw_tracking_target_screen(
            target_screen_width,
            target_screen_height,
            current_target_label,
            predicted_label=stable_gaze,
            step_text=(
                f"Moving-ball test: {tracking_test_index + 1}/{len(tracking_test_sequence)} "
                f"| hold={current_hold_seconds:.1f}s ignore={current_ignore_seconds:.1f}s"
            )
        )

        # فقط بعد از زمان ignore نمره‌گذاری می‌کنیم.
        # برای center از scoring جدا استفاده می‌شود تا lag خروجی live، center را خراب نکند.
        if elapsed_target >= current_ignore_seconds:
            if center_calibrated and gaze_ready:
                scoring_prediction = get_tracking_scoring_prediction(
                    current_target_label,
                    stable_gaze,
                    last_raw_gaze,
                    current_feature_row
                )
                if scoring_prediction is not None and str(scoring_prediction).lower() not in ["none", "null", ""]:
                    tracking_current_predictions.append(scoring_prediction)

        current_majority_label, current_vote_counts = majority_vote_prediction(
            tracking_current_predictions
        )

        cv2.putText(
            frame,
            f"Expected: {current_target_label} | Live: {stable_gaze} | Vote: {current_majority_label}",
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "Only the FULL SCREEN ball target is shown during the test.",
            (30, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        if elapsed_target >= current_hold_seconds:
            target_record = make_tracking_target_record(
                expected_label=current_target_label,
                predictions=tracking_current_predictions,
                target_x=target_x,
                target_y=target_y
            )

            tracking_test_samples.append(target_record)

            print(
                "[TARGET DONE] "
                f"expected={target_record['expected']} | "
                f"predicted={target_record['predicted']} | "
                f"votes={target_record['num_frame_votes']} | "
                f"vote_counts={target_record['vote_counts']}"
            )

            tracking_current_predictions = []
            tracking_test_index += 1
            tracking_test_start_time = now
            prediction_history.clear()
            stable_gaze = None  # هدف بعدی از خروجی هدف قبلی ارث نبرد

            if tracking_test_index >= len(tracking_test_sequence):
                tracking_test_running = False
                tracking_test_summary = calculate_tracking_accuracy(tracking_test_samples)
                print("[TRACKING TEST DONE]")
                print(tracking_test_summary)

                # بعد از پایان تست، خروجی‌ها و نمودارها خودکار ذخیره می‌شوند.
                # همچنان با S یا Q هم می‌توان دوباره ذخیره کرد.
                save_gaze_outputs(gaze_samples, tracking_test_samples)
                outputs_saved_once = True

    else:
        # قبل از زدن T یا بعد از پایان تست، هیچ پنجره توپ/بازی نمایش داده نمی‌شود.
        # فقط پنجره‌های دوربین/اطلاعات/نقشه نمایش داده می‌شوند.
        cv2.putText(
            frame,
            tracking_test_summary,
            (30, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    # ============================================================
    # نمایش نقطه زنده نگاه روی همان صفحه اصلی
    # ============================================================
    if (
        SHOW_LIVE_GAZE_POINT_ON_FRAME
        and current_frame_x is not None
        and current_frame_y is not None
    ):
        cv2.circle(
            frame,
            (int(current_frame_x), int(current_frame_y)),
            LIVE_GAZE_POINT_RADIUS,
            get_label_color(stable_gaze),
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            frame,
            (int(current_frame_x), int(current_frame_y)),
            LIVE_GAZE_POINT_RADIUS,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Gaze screen point ({int(current_mapped_x)}, {int(current_mapped_y)})",
            (max(10, int(current_frame_x) - 120), max(25, int(current_frame_y) - 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # ============================================================
    # پنجره نقشه نگاه
    # فعلاً این پنجره نمایش داده نمی‌شود؛ فقط داده‌ها در صورت نیاز ذخیره می‌شوند.
    # ============================================================
    gaze_map_display = None

    if SHOW_GAZE_MAP_WINDOW:
        gaze_map_display = gaze_map_canvas.copy()

        if current_map_x is not None and current_map_y is not None:
            cv2.circle(
                gaze_map_display,
                (int(current_map_x), int(current_map_y)),
                8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        cv2.putText(
            gaze_map_display,
            f"Samples: {len(gaze_samples)} | S=save  M=clear",
            (18, GAZE_MAP_HEIGHT - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    if tracking_test_running and target_screen_frame is not None:
        if not target_window_created:
            target_window_created = open_target_window(target_screen_width, target_screen_height)

        if target_window_created:
            cv2.imshow(TARGET_SCREEN_WINDOW_NAME, target_screen_frame)
            keep_target_window_front()

        if SHOW_ONLY_TARGET_DURING_TEST:
            close_non_target_windows()

    else:
        if target_window_created:
            safe_destroy_window(TARGET_SCREEN_WINDOW_NAME)
            target_window_created = False

        if SHOW_GAZE_MAP_WINDOW and gaze_map_display is not None:
            cv2.imshow("Gaze Map", gaze_map_display)

        cv2.imshow("Gaze Info Panel", info_panel)
        cv2.imshow("Frame", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("c") or key == ord("C"):
        center_calibrated = False
        calibrating_center = True
        calibration_start_time = time.time()
        calibration_samples = []
        center_values = None
        stable_gaze = None
        prediction_history.clear()
        feature_history.clear()
        raw_feature_smooth_state = None

        print("[INFO] Look at CENTER. Calibration started...")

    elif key == ord("r") or key == ord("R"):
        center_calibrated = False
        calibrating_center = False
        calibration_samples = []
        center_values = None
        stable_gaze = None
        prediction_history.clear()
        feature_history.clear()
        raw_feature_smooth_state = None

        last_raw_gaze = "-"
        last_conf = 0.0

        last_up_evidence = 0
        last_up_prob = 0.0

        last_down_evidence = 0
        last_down_prob = 0.0

        last_center_prob = 0.0

        print("[INFO] Calibration reset.")

    elif key == ord("t") or key == ord("T"):
        if not ENABLE_TRACKING_TEST:
            print("[INFO] Tracking test is disabled by ENABLE_TRACKING_TEST=False.")
        elif center_calibrated:
            if RANDOMIZE_TRACKING_SEQUENCE:
                tracking_test_sequence = make_random_tracking_sequence()
                print("[INFO] Randomized tracking sequence:", tracking_test_sequence)

            tracking_test_running = True
            tracking_test_index = 0
            tracking_test_start_time = time.time()
            tracking_test_samples = []
            tracking_current_predictions = []
            tracking_test_summary = "Moving-ball test running... follow the ball with your eyes."
            prediction_history.clear()
            stable_gaze = None
            last_raw_gaze = "-"

            if SHOW_ONLY_TARGET_DURING_TEST:
                close_non_target_windows()

            if not target_window_created:
                target_window_created = open_target_window(target_screen_width, target_screen_height)

            if target_window_created:
                keep_target_window_front()

            print("[INFO] Moving-ball tracking test started. Follow the ball with your eyes.")

        else:
            print("[WARNING] First calibrate center by pressing C.")


    elif key == ord("m") or key == ord("M"):
        gaze_samples = []
        gaze_map_canvas = create_blank_gaze_map()
        last_gaze_record_time = 0.0
        last_mapped_x = None
        last_mapped_y = None
        last_map_x = None
        last_map_y = None

        print("[INFO] Gaze map cleared.")

    elif key == ord("s") or key == ord("S"):
        save_gaze_outputs(gaze_samples, tracking_test_samples)
        outputs_saved_once = True

    elif key == ord("q") or key == ord("Q"):
        if AUTO_SAVE_ON_EXIT:
            save_gaze_outputs(gaze_samples, tracking_test_samples)
            outputs_saved_once = True
        break


cap.release()
cv2.destroyAllWindows()
face_mesh.close()

print("[DONE] Live gaze prediction app closed.")