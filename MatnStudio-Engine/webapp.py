import os
import sys
import math
import json
import base64
import argparse
import unicodedata
import urllib.request
import urllib.parse
from io import BytesIO
from PIL import Image, ImageDraw
import fitz
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from flask import Flask, request, jsonify, render_template, send_file
from ultralytics import YOLO
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model import Model
from dataset import NormalizePAD
from utils import CTCLabelConverter, AttnLabelConverter

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MODEL_PATH = (
    os.path.join(BASE_DIR, "best_norm_ED.pth")
    if os.path.exists(os.path.join(BASE_DIR, "best_norm_ED.pth"))
    else os.path.join(BASE_DIR, "best_urdu.pth")
)
YOLO_PATH = os.path.join(BASE_DIR, "yolov8m_UrduDoc.pt")
GLYPHS_PATH = os.path.join(BASE_DIR, "UrduGlyphs.txt")


def deskew_and_enhance(pil_img: Image.Image, apply_clahe: bool = True, apply_deskew: bool = True) -> Image.Image:
    """Stage 1 Box 2: Projection-Profile Deskewing (-15..+15 deg) & CLAHE Illumination Normalization."""
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if apply_deskew and min(gray.shape[:2]) > 64:
        inv = 255 - gray
        _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        best_angle = 0.0
        max_var = -1.0
        h, w = thresh.shape
        small = cv2.resize(thresh, (max(1, w // 2), max(1, h // 2)))
        sh, sw = small.shape
        center = (sw // 2, sh // 2)
        for angle in np.linspace(-7.0, 7.0, 29):
            M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
            rotated = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            hist = np.sum(rotated, axis=1, dtype=np.float32)
            var = float(np.var(hist))
            if var > max_var:
                max_var = var
                best_angle = float(angle)
        if abs(best_angle) >= 0.5:
            M_full = cv2.getRotationMatrix2D((w // 2, h // 2), best_angle, 1.0)
            rgb = cv2.warpAffine(rgb, M_full, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

    if apply_clahe:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        rgb = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    return Image.fromarray(rgb)


def sort_boxes_rtl_multicolumn(boxes: list, img_width: int) -> list:
    """Stage 1 Box 4: Right-to-Left Multi-Column Clustering + Top-to-Bottom Vertical Line Sorting."""
    if len(boxes) <= 1:
        return boxes

    narrow_boxes = [b for b in boxes if (b[2] - b[0]) < 0.55 * img_width]
    if len(narrow_boxes) < max(3, int(0.6 * len(boxes))):
        return sorted(boxes, key=lambda b: b[1])

    centers_x = sorted([(b[0] + b[2]) / 2.0 for b in narrow_boxes], reverse=True)
    col_Gap_thresh = 0.18 * img_width
    col_pivots = [centers_x[0]]
    for cx in centers_x[1:]:
        if abs(col_pivots[-1] - cx) > col_Gap_thresh:
            col_pivots.append(cx)

    if len(col_pivots) <= 1:
        return sorted(boxes, key=lambda b: b[1])

    columns = [[] for _ in col_pivots]
    for b in boxes:
        cx = (b[0] + b[2]) / 2.0
        best_col = min(range(len(col_pivots)), key=lambda idx: abs(col_pivots[idx] - cx))
        columns[best_col].append(b)

    ordered = []
    for col in columns:
        ordered.extend(sorted(col, key=lambda b: b[1]))
    return ordered


def init_recognition_engine():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_max_length', type=int, default=100)
    parser.add_argument('--imgH', type=int, default=32)
    parser.add_argument('--imgW', type=int, default=400)
    parser.add_argument('--rgb', action='store_true', default=False)
    parser.add_argument('--FeatureExtraction', type=str, default='HRNet')
    parser.add_argument('--SequenceModeling', type=str, default='DBiLSTM')
    parser.add_argument('--Prediction', type=str, default='CTC')
    parser.add_argument('--num_fiducial', type=int, default=20)
    parser.add_argument('--input_channel', type=int, default=1)
    parser.add_argument('--output_channel', type=int, default=32)
    parser.add_argument('--hidden_size', type=int, default=256)
    opt, _ = parser.parse_known_args([])

    with open(GLYPHS_PATH, "r", encoding="utf-8") as f:
        content = ''.join([line.strip('\n') for line in f.readlines()])
    opt.character = content + " "
    opt.device = device
    opt.saved_model = MODEL_PATH

    converter = CTCLabelConverter(opt.character) if 'CTC' in opt.Prediction else AttnLabelConverter(opt.character)
    opt.num_class = len(converter.character)

    model = Model(opt).to(device)
    state_dict = torch.load(opt.saved_model, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, converter, opt


print("[MatnStudio] Initializing Urdu Nastaleeq OCR Engine...")
recognition_model, converter, opt = init_recognition_engine()
print("[MatnStudio] Recognition Engine Ready.")

detection_model = None
if os.path.exists(YOLO_PATH):
    print("[MatnStudio] Initializing Full-Page Document Layout Detector...")
    detection_model = YOLO(YOLO_PATH)
    print("[MatnStudio] Layout Detector Ready.")


def recognize_line(pil_img: Image.Image, return_conf: bool = False):
    if opt.rgb:
        img = pil_img.convert('RGB')
    else:
        img = pil_img.convert('L')
    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = img.size
    if h == 0 or w == 0:
        return ("", 0.0) if return_conf else ""
    ratio = w / float(h)
    if math.ceil(opt.imgH * ratio) > opt.imgW:
        resized_w = opt.imgW
    else:
        resized_w = max(1, math.ceil(opt.imgH * ratio))

    img = img.resize((resized_w, opt.imgH), Image.Resampling.BICUBIC)
    transform = NormalizePAD((1, opt.imgH, opt.imgW))
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = recognition_model(img_tensor)
        probs = F.softmax(preds, dim=2)
        max_probs, preds_index = probs.max(2)
        preds_size = torch.IntTensor([preds.size(1)])
        preds_str = converter.decode(preds_index.data, preds_size.data)[0]

        non_blank_mask = preds_index[0] != 0
        if non_blank_mask.any():
            conf_score = float(max_probs[0][non_blank_mask].mean().item()) * 100.0
        else:
            conf_score = float(max_probs[0].mean().item()) * 100.0

    norm_str = unicodedata.normalize("NFC", preds_str)
    if return_conf:
        return norm_str, round(conf_score, 1)
    return norm_str


def pil_to_base64(pil_img: Image.Image) -> str:
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/pdf/render", methods=["POST"])
def api_pdf_render():
    if "pdf" not in request.files:
        return jsonify({"error": "No PDF document provided"}), 400
    pdf_bytes = request.files["pdf"].read()
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        return jsonify({"error": f"Invalid PDF file: {str(e)}"}), 400

    total_pages = len(doc)
    max_pages = min(total_pages, 20)
    pages_out = []
    for pno in range(max_pages):
        page = doc.load_page(pno)
        pix = page.get_pixmap(dpi=165)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages_out.append({
            "page_num": pno + 1,
            "width": img.width,
            "height": img.height,
            "image": pil_to_base64(img)
        })
    doc.close()
    return jsonify({
        "total_pages": total_pages,
        "rendered_pages": len(pages_out),
        "pages": pages_out
    })


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    mode = request.form.get("mode", "line")

    if "image" in request.files:
        pil_img = Image.open(request.files["image"].stream).convert("RGB")
    elif request.form.get("image_base64"):
        b64_str = request.form.get("image_base64")
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        pil_img = Image.open(BytesIO(base64.b64decode(b64_str))).convert("RGB")
    else:
        return jsonify({"error": "No document scan provided"}), 400

    # Support interactive Region-of-Interest (ROI) manual crop (normalized 0..1 coordinates)
    try:
        rx1 = float(request.form.get("roi_x1", -1))
        ry1 = float(request.form.get("roi_y1", -1))
        rx2 = float(request.form.get("roi_x2", -1))
        ry2 = float(request.form.get("roi_y2", -1))
        if 0.0 <= rx1 < rx2 <= 1.0 and 0.0 <= ry1 < ry2 <= 1.0:
            w, h = pil_img.size
            cx1, cy1 = int(rx1 * w), int(ry1 * h)
            cx2, cy2 = int(rx2 * w), int(ry2 * h)
            if (cx2 - cx1) > 8 and (cy2 - cy1) > 8:
                pil_img = pil_img.crop((cx1, cy1, cx2, cy2))
    except Exception:
        pass

    enhance_flag = request.form.get("enhance", "true").lower() != "false"

    if mode == "page" and detection_model is not None:
        if enhance_flag:
            pil_img = deskew_and_enhance(pil_img, apply_clahe=True, apply_deskew=True)

        results = detection_model.predict(
            source=pil_img, conf=0.25, iou=0.20, imgsz=640, augment=True, save=False, nms=True, device=device
        )
        boxes = results[0].boxes.xyxy.cpu().numpy().tolist()
        boxes = sort_boxes_rtl_multicolumn(boxes, pil_img.width)

        if not boxes:
            pred_text, conf_score = recognize_line(pil_img, return_conf=True)
            return jsonify({
                "text": pred_text,
                "num_lines": 1,
                "avg_confidence": conf_score,
                "low_conf_count": 1 if conf_score < 85.0 else 0,
                "img_width": pil_img.width,
                "img_height": pil_img.height,
                "lines": [{
                    "line_num": 1,
                    "text": pred_text,
                    "confidence": conf_score,
                    "low_confidence": conf_score < 85.0,
                    "bbox": [0, 0, pil_img.width, pil_img.height],
                    "crop_image": pil_to_base64(pil_img)
                }]
            })

        annotated = pil_img.copy()
        draw = ImageDraw.Draw(annotated)
        texts = []
        lines_detail = []
        conf_list = []
        low_conf_count = 0

        for box in boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cropped = pil_img.crop((x1, y1, x2, y2))
            line_text, conf_score = recognize_line(cropped, return_conf=True)
            if line_text.strip():
                idx = len(texts) + 1
                is_low = conf_score < 85.0
                if is_low:
                    low_conf_count += 1
                texts.append(line_text)
                conf_list.append(conf_score)
                box_color = (180, 83, 9) if is_low else (31, 58, 95)
                draw.rectangle([x1, y1, x2, y2], fill=None, outline=box_color, width=3)
                tag_w, tag_h = 34, 20
                tag_y1 = max(0, y1 - tag_h)
                draw.rectangle([x2 - tag_w, tag_y1, x2, tag_y1 + tag_h], fill=box_color)
                draw.text((x2 - tag_w + 5, tag_y1 + 2), f"#{idx}", fill=(255, 255, 255))
                lines_detail.append({
                    "line_num": idx,
                    "text": line_text,
                    "confidence": conf_score,
                    "low_confidence": is_low,
                    "bbox": [x1, y1, x2, y2],
                    "crop_image": pil_to_base64(cropped)
                })

        avg_conf = round(sum(conf_list) / len(conf_list), 1) if conf_list else 0.0
        return jsonify({
            "text": "\n".join(texts),
            "num_lines": len(texts),
            "avg_confidence": avg_conf,
            "low_conf_count": low_conf_count,
            "img_width": pil_img.width,
            "img_height": pil_img.height,
            "annotated_image": pil_to_base64(annotated),
            "lines": lines_detail
        })
    else:
        pred_text, conf_score = recognize_line(pil_img, return_conf=True)
        return jsonify({
            "text": pred_text,
            "num_lines": 1,
            "avg_confidence": conf_score,
            "low_conf_count": 1 if conf_score < 85.0 else 0,
            "img_width": pil_img.width,
            "img_height": pil_img.height,
            "lines": [{
                "line_num": 1,
                "text": pred_text,
                "confidence": conf_score,
                "low_confidence": conf_score < 85.0,
                "bbox": [0, 0, pil_img.width, pil_img.height],
                "crop_image": pil_to_base64(pil_img)
            }]
        })


@app.route("/api/translate", methods=["POST"])
def api_translate():
    payload = request.get_json(silent=True) or {}
    urdu_text = (payload.get("text") or "").strip()
    if not urdu_text:
        return jsonify({"error": "No Urdu text to translate"}), 400

    try:
        q = urllib.parse.quote(urdu_text[:4500])
        url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=ur&tl=en&dt=t&q={q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        translated_parts = [seg[0] for seg in raw[0] if seg and seg[0]]
        english_text = "".join(translated_parts).strip()

        sentences = [s.strip() for s in english_text.replace("\n", ". ").split(".") if len(s.strip()) > 12]
        summary_points = sentences[:3] if sentences else [english_text]
        urdu_words = len(urdu_text.split())
        urdu_lines = len([ln for ln in urdu_text.splitlines() if ln.strip()])

        return jsonify({
            "english_text": english_text,
            "summary_points": summary_points,
            "stats": f"{urdu_lines} lines • {urdu_words} Urdu words translated"
        })
    except Exception as e:
        return jsonify({"error": f"Translation service error: {str(e)}"}), 500


@app.route("/api/tts", methods=["GET"])
def api_tts():
    text = (request.args.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Empty text"}), 400
    chunk = text[:190]
    try:
        q = urllib.parse.quote(chunk)
        url = f"https://translate.google.com/translate_tts?ie=UTF-8&client=tw-ob&tl=ur&q={q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            audio_bytes = resp.read()
        return send_file(BytesIO(audio_bytes), mimetype="audio/mpeg")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/docx", methods=["POST"])
def api_export_docx():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Empty manuscript"}), 400

    doc = Document()
    for line in text.splitlines():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pPr = p._p.get_or_add_pPr()
        bidi = OxmlElement('w:bidi')
        bidi.set(qn('w:val'), '1')
        pPr.append(bidi)

        run = p.add_run(line)
        run.font.name = "Jameel Noori Nastaleeq"
        run.font.size = Pt(16)
        rPr = run._r.get_or_add_rPr()
        rtl = OxmlElement('w:rtl')
        rtl.set(qn('w:val'), '1')
        rPr.append(rtl)

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name="MatnStudio_Urdu_Manuscript.docx",
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


if __name__ == "__main__":
    print("\n========================================================")
    print("  MatnStudio — Commercial Urdu Nastaleeq OCR Suite")
    print("  Live at: http://127.0.0.1:5000")
    print("========================================================\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
