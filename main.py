#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hard-coded Label OCR
- بدون آرگومان؛ مسیر تصویر، مختصات مستطیل‌ها و سایر تنظیمات در همین فایل ثابت شده‌اند.
- تصویر را به بوم 800x300 (WxH) تغییر اندازه می‌دهد، دو مستطیل روی آن می‌کشد،
  OCR را روی هر ناحیه اجرا می‌کند و خروجی را چاپ می‌کند و تصویر حاشیه‌نویسی‌شده را ذخیره می‌کند.

پیش‌نیازها:
  sudo apt update && sudo apt install -y tesseract-ocr tesseract-ocr-eng   # برای فارسی: tesseract-ocr-fas
  pip install -r req.txt
"""

from pathlib import Path
import cv2
import numpy as np
import pytesseract

# =========================
# ====== تنظیمات ثابت ======
# مسیر تصویر ورودی (در صورت نیاز تغییر دهید)
IMAGE_PATH = "./test.jpg"

# مسیر خروجی تصویر حاشیه‌نویسی‌شده
OUTPUT_PATH = "./test2.png"

# ابعاد بوم نهایی (Width x Height)
TARGET_W = 800
TARGET_H = 300

# مستطیل‌ها روی بوم 800x300 (x1, y1, x2, y2)
RECT1 = (72, 140, 280, 180)
RECT2 = (72, 200, 700, 260)

# تنظیمات پردازش و OCR
KEEP_ASPECT = True       # حفظ نسبت تصویر با پد سفید
LANG = "eng"             # در صورت نصب بسته فارسی: "eng+fas" یا "fas"
DIGITS_ONLY = False      # اگر متن فقط عدد است True کنید
BINARIZE = True          # دودویی‌سازی (Otsu)
DENOISE = True           # نویزگیری median
SCALE_UP = 2             # بزرگ‌نمایی ROI قبل از OCR
# =========================

def letterbox_resize(img, target_w=TARGET_W, target_h=TARGET_H, keep_aspect=True, pad_color=(255,255,255)):
    h, w = img.shape[:2]
    if not keep_aspect:
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return canvas

def valid_rect(x1, y1, x2, y2, w=TARGET_W, h=TARGET_H):
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid rectangle: {(x1,y1,x2,y2)} for canvas {w}x{h}")
    return x1, y1, x2, y2

def preprocess_roi(roi, binarize=True, denoise=True, scale_up=2):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if denoise:
        gray = cv2.medianBlur(gray, 3)
    if binarize:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        th = gray
    if scale_up and scale_up > 1:
        th = cv2.resize(th, None, fx=scale_up, fy=scale_up, interpolation=cv2.INTER_LINEAR)
    return th

def ocr_roi(roi_img, lang="eng", digits_only=False):
    config = "--oem 3 --psm 6"
    if digits_only:
        config += " -c tessedit_char_whitelist=0123456789.-"
    text = pytesseract.image_to_string(roi_img, lang=lang, config=config)
    text = text.strip().replace('\\n', ' ').replace('\\x0c', '').strip()
    return text

def draw_annotated(img, rects, texts):
    annotated = img.copy()
    for (x1, y1, x2, y2), t in zip(rects, texts):
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = (t[:40] + '…') if len(t) > 40 else t
        tx, ty = x1, max(15, y1 - 8)
        cv2.putText(annotated, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return annotated

def main():
    in_path = Path(IMAGE_PATH)
    if not in_path.exists():
        raise SystemExit(f"Image not found: {in_path}")

    img = cv2.imread(str(in_path))
    if img is None:
        raise SystemExit(f"Failed to read image: {in_path}")

    # Resize (letterbox or direct)
    resized = letterbox_resize(img, TARGET_W, TARGET_H, keep_aspect=KEEP_ASPECT)

    # Rectangles check
    r1 = valid_rect(*RECT1, w=TARGET_W, h=TARGET_H)
    r2 = valid_rect(*RECT2, w=TARGET_W, h=TARGET_H)

    # Extract ROIs
    x1, y1, x2, y2 = r1
    roi1 = resized[y1:y2, x1:x2]
    x1, y1, x2, y2 = r2
    roi2 = resized[y1:y2, x1:x2]

    # Preprocess
    roi1_p = preprocess_roi(roi1, binarize=BINARIZE, denoise=DENOISE, scale_up=SCALE_UP)
    roi2_p = preprocess_roi(roi2, binarize=BINARIZE, denoise=DENOISE, scale_up=SCALE_UP)

    # OCR
    txt1 = ocr_roi(roi1_p, lang=LANG, digits_only=DIGITS_ONLY)
    txt2 = ocr_roi(roi2_p, lang=LANG, digits_only=DIGITS_ONLY)

    print("=== OCR RESULTS ===")
    print(f"Rect1 {RECT1}: {txt1}")
    print(f"Rect2 {RECT2}: {txt2}")

    # Save annotated image
    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_annotated(resized, [RECT1, RECT2], [txt1, txt2])
    cv2.imwrite(str(out_path), annotated)
    print(f"Annotated image saved to: {out_path}")

if __name__ == "__main__":
    main()