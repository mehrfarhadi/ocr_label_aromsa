#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flask OCR API
POST /ocr
- multipart/form-data:
    image: file upload (required)
    rects: JSON list of rectangles on the RESIZED canvas (default 800x300),
           e.g. [[40,80,360,220],[440,80,760,220]] (required)
    keep_aspect: "true"/"false" (default "true")
    target_w: int (default 800)
    target_h: int (default 300)
    lang: str (default "eng") e.g. "eng", "fas", or "eng+fas"
    digits_only: "true"/"false" (default "false")
    binarize: "true"/"false" (default "true")
    denoise: "true"/"false" (default "true")
    scale_up: int (default 2)
    return_annotated: "true"/"false" (default "false")

Returns JSON:
{
  "texts": [...],
  "rects": [...],
  "width": 800,
  "height": 300,
  "annotated_png_b64": "..."  # only if return_annotated=true
}
"""

import base64
import json
from typing import Tuple

import cv2
import numpy as np
import pytesseract
from flask import Flask, jsonify, request

app = Flask(__name__)

def to_bool(x: str, default: bool) -> bool:
    if x is None:
        return default
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}

def letterbox_resize(img, target_w=800, target_h=300, keep_aspect=True, pad_color=(255,255,255)):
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

def valid_rect(x1, y1, x2, y2, w=800, h=300) -> Tuple[int,int,int,int]:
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
    text = text.strip().replace("\n", " ").replace("\x0c", "").strip()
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

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/ocr")
def ocr_endpoint():
    try:
        if "image" not in request.files:
            return jsonify({"error": "image file is required"}), 400
        file = request.files["image"]
        data = file.read()
        if not data:
            return jsonify({"error": "empty image file"}), 400

        # Decode image
        img_array = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "unable to decode image"}), 400

        # Rectangles (JSON string)
        rects_raw = request.form.get("rects")
        if not rects_raw:
            return jsonify({"error": "rects is required (JSON like [[x1,y1,x2,y2], ...])"}), 400
        try:
            rects_list = json.loads(rects_raw)
            if not isinstance(rects_list, list) or not all(isinstance(r, (list, tuple)) and len(r) == 4 for r in rects_list):
                return jsonify({"error": "rects must be a list of 4-length lists"}), 400
        except json.JSONDecodeError as e:
            return jsonify({"error": f"rects JSON parse error: {str(e)}"}), 400

        # Options
        keep_aspect = to_bool(request.form.get("keep_aspect"), True)
        target_w = int(request.form.get("target_w", 800))
        target_h = int(request.form.get("target_h", 300))
        lang = request.form.get("lang", "eng")
        digits_only = to_bool(request.form.get("digits_only"), False)
        binarize = to_bool(request.form.get("binarize"), True)
        denoise = to_bool(request.form.get("denoise"), True)
        scale_up = int(request.form.get("scale_up", 2))
        return_annotated = to_bool(request.form.get("return_annotated"), False)

        # Resize to canvas
        canvas = letterbox_resize(img, target_w, target_h, keep_aspect=keep_aspect)

        # OCR each rect in order
        valid_rects = [valid_rect(*r, w=target_w, h=target_h) for r in rects_list]
        texts = []
        for (x1, y1, x2, y2) in valid_rects:
            roi = canvas[y1:y2, x1:x2]
            roi_p = preprocess_roi(roi, binarize=binarize, denoise=denoise, scale_up=scale_up)
            txt = ocr_roi(roi_p, lang=lang, digits_only=digits_only)
            texts.append(txt)

        resp = {
            "texts": texts,
            "rects": [list(r) for r in valid_rects],
            "width": target_w,
            "height": target_h,
        }

        if return_annotated:
            annotated = draw_annotated(canvas, valid_rects, texts)
            ok, buf = cv2.imencode(".png", annotated)
            if ok:
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                resp["annotated_png_b64"] = b64

        return jsonify(resp)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Dev server
    app.run(host="0.0.0.0", port=8000, debug=True)
