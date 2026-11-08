import os
import sys
import math
import base64
import argparse
import unicodedata
from io import BytesIO
from PIL import Image, ImageDraw
import torch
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

MODEL_PATH = os.path.join(BASE_DIR, "best_urdu.pth")
YOLO_PATH = os.path.join(BASE_DIR, "yolov8m_UrduDoc.pt")
GLYPHS_PATH = os.path.join(BASE_DIR, "UrduGlyphs.txt")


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


def recognize_line(pil_img: Image.Image) -> str:
    if opt.rgb:
        img = pil_img.convert('RGB')
    else:
        img = pil_img.convert('L')
    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w, h = img.size
    if h == 0 or w == 0:
        return ""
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
        preds_size = torch.IntTensor([preds.size(1)])
        _, preds_index = preds.max(2)
        preds_str = converter.decode(preds_index.data, preds_size.data)[0]
    return unicodedata.normalize("NFC", preds_str)


def pil_to_base64(pil_img: Image.Image) -> str:
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    mode = request.form.get("mode", "line")

    if "image" not in request.files:
        return jsonify({"error": "No document scan provided"}), 400

    pil_img = Image.open(request.files["image"].stream).convert("RGB")

    if mode == "page" and detection_model is not None:
        results = detection_model.predict(
            source=pil_img, conf=0.2, imgsz=1280, save=False, nms=True, device=device
        )
        boxes = results[0].boxes.xyxy.cpu().numpy().tolist()
        boxes.sort(key=lambda x: x[1])

        if not boxes:
            pred_text = recognize_line(pil_img)
            return jsonify({"text": pred_text, "num_lines": 1})

        annotated = pil_img.copy()
        draw = ImageDraw.Draw(annotated)
        texts = []
        for box in boxes:
            draw.rectangle(box, fill=None, outline=(31, 58, 95), width=3)
            cropped = pil_img.crop(box)
            line_text = recognize_line(cropped)
            if line_text.strip():
                texts.append(line_text)

        return jsonify({
            "text": "\n".join(texts),
            "num_lines": len(texts),
            "annotated_image": pil_to_base64(annotated)
        })
    else:
        pred_text = recognize_line(pil_img)
        return jsonify({
            "text": pred_text,
            "num_lines": 1
        })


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
