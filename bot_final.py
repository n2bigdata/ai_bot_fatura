# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 18:32:35 2025

@author: José Antônio
"""

# Requisitos:
# pip install gradio opencv-python pillow pytesseract python-dateutil reportlab requests pymupdf pyyaml
# Linux: sudo apt-get install tesseract-ocr
# (opcional) sudo apt-get install tesseract-ocr-por  # melhora acurácia em PT-BR

import os, io, re, json, tempfile, csv
from datetime import datetime
from dateutil.parser import parse as dtparse

import gradio as gr
import requests
import cv2
import pytesseract
import numpy as np
from PIL import Image
import fitz  # PyMuPDF
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# ================== CONFIG ==================
MODEL = "openai/gpt-oss-20b:free"
API_KEY = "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"  # chave que você pediu pra embutir

# Se o Tesseract PT-BR não estiver instalado, comente a linha abaixo:
# OCR_LANG = "por"
OCR_LANG = None  # fallback automático

def _ocr_cfg(psm=6):
    lang = f"-l {OCR_LANG}" if OCR_LANG else ""
    return f"--oem 3 --psm {psm} {lang}".strip()

# ================== 4 TEMPLATES NEOENERGIA ==================
# ROIs = (x, y, w, h) em coordenadas relativas (0..1).
# -- Ajuste fino rápido: aumentar/diminuir w/h em 0.01 se comer letra/número.

TEMPLATE_2013 = {
    "name": "neoenergia_2013_brasilia",
    "anchors": {
        "header": [0.02, 0.02, 0.55, 0.10],
        "pattern": r"NEOENERGIA\s+BRAS[IÍ]LIA"
    },
    "fields": {
        "identificacao": {"roi":[0.74,0.19,0.22,0.06], "regex": r"(\d[\d\.\-]+)"},  # “Informe este número de identificação”
        "vencimento":    {"roi":[0.39,0.22,0.20,0.06], "post":"date"},
        "consumo_kwh":   {"roi":[0.60,0.22,0.20,0.06], "regex": r"(\d[\d\.]+)", "post":"int"},  # “Total kWh faturado”
        "total":         {"roi":[0.72,0.74,0.23,0.08], "post":"money"},
        "icms_valor":    {"roi":[0.58,0.86,0.36,0.06], "regex": r"ICMS.*?([\d\.,]+)", "post":"money"},
        "pis_valor":     {"roi":[0.58,0.90,0.36,0.06], "regex": r"PIS.*?([\d\.,]+)",  "post":"money"},
        "cofins_valor":  {"roi":[0.58,0.94,0.36,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras": {
        "cip_search_area": [0.50,0.58,0.45,0.22],
        "cip_regex": r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I\.?\s*P[UÚ]BLICA.*?([\d\.,]+)"
    }
}

TEMPLATE_2018 = {
    "name": "neoenergia_2018_segunda_via",
    "anchors": {
        "header": [0.02, 0.03, 0.55, 0.10],
        "pattern": r"Neoenergia|NEOENERGIA"
    },
    "fields": {
        "identificacao": {"roi":[0.13,0.22,0.22,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":    {"roi":[0.72,0.18,0.24,0.07], "post":"date"},
        "consumo_kwh":   {"roi":[0.52,0.45,0.42,0.06], "regex": r"(\d[\d\.]*)", "post":"int"}, # “Consumo medido em kWh”
        "total":         {"roi":[0.68,0.75,0.28,0.08], "post":"money"},
        "icms_valor":    {"roi":[0.56,0.86,0.38,0.06], "regex": r"ICMS.*?([\d\.,]+)","post":"money"},
        "pis_valor":     {"roi":[0.56,0.90,0.38,0.06], "regex": r"PIS.*?([\d\.,]+)", "post":"money"},
        "cofins_valor":  {"roi":[0.56,0.93,0.38,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras": {
        "cip_search_area": [0.52,0.57,0.40,0.18],
        "cip_regex": r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I\.?\s*P[UÚ]BLICA.*?([\d\.,]+)"
    }
}

TEMPLATE_2021 = {
    "name": "neoenergia_2021_azul",
    "anchors": {
        "header": [0.02,0.03,0.55,0.10],
        "pattern": r"NEOENERGIA\s+BRAS[IÍ]LIA"
    },
    "fields": {
        "identificacao": {"roi":[0.18,0.27,0.26,0.06], "regex": r"(\d[\d\.\-]+)"},  # abaixo de “Identificação”
        "vencimento":    {"roi":[0.74,0.24,0.22,0.07], "post":"date"},
        "consumo_kwh":   {"roi":[0.52,0.38,0.35,0.05], "regex": r"(\d[\d\.]+)", "post":"int"},  # “Consumo medido kWh” / tabelas
        "total":         {"roi":[0.73,0.74,0.23,0.08], "post":"money"},
        "icms_valor":    {"roi":[0.56,0.86,0.38,0.06], "regex": r"ICMS.*?([\d\.,]+)","post":"money"},
        "pis_valor":     {"roi":[0.56,0.90,0.38,0.06], "regex": r"PIS.*?([\d\.,]+)","post":"money"},
        "cofins_valor":  {"roi":[0.56,0.93,0.38,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras": {
        "cip_search_area": [0.52,0.58,0.42,0.22],
        "cip_regex": r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I\.?\s*P[UÚ]BLICA.*?([\d\.,]+)"
    }
}

TEMPLATE_2025_NF3E = {
    "name": "neoenergia_2025_nf3e_verde",
    "anchors": {
        "header": [0.02,0.04,0.60,0.10],
        "pattern": r"Neoenergia\s+Brasilia|NF3E|Chave de acesso"
    },
    "fields": {
        # cartão superior com cod. cliente e vencimento
        "identificacao": {"roi":[0.40,0.15,0.20,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":    {"roi":[0.73,0.23,0.22,0.06], "post":"date"},
        "consumo_kwh":   {"roi":[0.08,0.62,0.84,0.10], "regex": r"CONSUMO.*?(\d{2,})", "post":"int"}, # linha “CONSUMO ATIVO...”
        "total":         {"roi":[0.25,0.23,0.18,0.06], "post":"money"},  # “TOTAL A PAGAR (R$)”
        # tributos aparecem na tabela inferior direita
        "icms_valor":    {"roi":[0.62,0.76,0.33,0.08], "regex": r"ICMS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
        "pis_valor":     {"roi":[0.62,0.76,0.33,0.08], "regex": r"PIS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
        "cofins_valor":  {"roi":[0.62,0.76,0.33,0.08], "regex": r"COFINS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
    },
    "extras": {
        "cip_search_area": [0.10,0.70,0.80,0.10],
        "cip_regex": r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
    }
}

TEMPLATES = [TEMPLATE_2025_NF3E, TEMPLATE_2021, TEMPLATE_2018, TEMPLATE_2013]

# ================== OCR / IMAGE UTILS ==================
def load_first_page_as_rgb(path: str) -> Image.Image:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png",".jpg",".jpeg",".webp"):
        return Image.open(path).convert("RGB")
    if ext == ".pdf":
        doc = fitz.open(path)
        page = doc[0]
        pix = page.get_pixmap(dpi=300, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        return img
    raise RuntimeError("Formato não suportado. Envie PNG/JPG/PDF.")

def preprocess_for_ocr(pil_img: Image.Image) -> np.ndarray:
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    thr  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    return thr

def ocr_any(img_bin: np.ndarray, psm=6) -> str:
    cfg = _ocr_cfg(psm)
    return pytesseract.image_to_string(img_bin, config=cfg).strip()

def ocr_roi(img_bin: np.ndarray, roi_rel, psm=6) -> str:
    h, w = img_bin.shape
    x,y,ww,hh = roi_rel
    x1,y1,x2,y2 = int(x*w), int(y*h), int((x+ww)*w), int((y+hh)*h)
    crop = img_bin[y1:y2, x1:x2]
    return ocr_any(crop, psm=psm)

# ================== POSTPROCESS ==================
def to_money(s):
    if not s: return None
    s = re.sub(r"[^\d,\.]", "", s)
    if not s: return None
    s = s.replace(".", "").replace(",", ".")
    try: return float(s)
    except: return None

def to_int(s):
    if not s: return None
    m = re.search(r"(\d[\d\.]*)", s)
    if not m: return None
    try: return int(m.group(1).replace(".",""))
    except: return None

def to_date(s):
    if not s: return None
    try: return dtparse(s, dayfirst=True).date().isoformat()
    except: return None

def postproc(val, kind):
    if kind == "money": return to_money(val)
    if kind == "int":   return to_int(val)
    if kind == "date":  return to_date(val)
    return val

# ================== TEMPLATE ENGINE ==================
def detect_template(img_bin: np.ndarray):
    for tpl in TEMPLATES:
        header = tpl["anchors"]["header"]
        pattern = tpl["anchors"]["pattern"]
        text = ocr_roi(img_bin, header, psm=6)
        if re.search(pattern, text, re.I):
            return tpl
    return None

def extract_zonal(img_bin: np.ndarray, tpl: dict) -> dict:
    data = {}
    for k, meta in tpl["fields"].items():
        raw = ocr_roi(img_bin, meta["roi"], psm=6)
        if "regex" in meta:
            m = re.search(meta["regex"], raw, re.I|re.S)
            raw = m.group(1) if m else raw
        if "post" in meta:
            raw = postproc(raw, meta["post"])
        data[k] = raw
    # extras (CIP)
    extras = tpl.get("extras",{})
    if extras:
        area = extras.get("cip_search_area")
        rgx  = extras.get("cip_regex")
        if area and rgx:
            chunk = ocr_roi(img_bin, area, psm=6)
            m = re.search(rgx, chunk, re.I|re.S)
            data["cip_valor"] = to_money(m.group(1)) if m else None
    return data

def extract_generic(img_bin: np.ndarray) -> dict:
    full = ocr_any(img_bin)
    d = {}
    # genéricos
    def money(rx):
        m = re.search(rx, full, re.I|re.S)
        return to_money(m.group(1)) if m else None
    def text(rx):
        m = re.search(rx, full, re.I|re.S)
        return m.group(1).strip() if m else None
    d["total"] = money(r"TOTAL\s*A\s*PAGAR.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["vencimento"] = text(r"Vencimento[:\s]*([0-9]{1,2}[\/\.\-][0-9]{1,2}[\/\.\-][0-9]{2,4})")
    d["identificacao"] = text(r"(Identifica\w*|C[ÓO]DIGO\s+DO\s+CLIENTE)[^\d]*(\d[\d\.\-]+)")
    d["consumo_kwh"] = to_int(text(r"(Total\s*kWh\s*faturado|Consumo\s+medido.*kWh|CONSUMO\s+ATIVO).*?(\d{3,})"))
    d["icms_valor"] = money(r"\bICMS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["pis_valor"] = money(r"\bPIS(?:/PASEP)?\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["cofins_valor"] = money(r"\bCOFINS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["cip_valor"] = money(r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    return d

# ================== LLM (só limpar/completar) ==================
def call_llm_cleanup(raw_text: str, pre_fields: dict):
    system = ("Você normaliza dados de faturas de energia brasileiras. "
              "Recebe texto OCR + campos pré-extraídos e devolve APENAS JSON limpo/completado. "
              "Use null se não tiver certeza.")
    prompt = f"""
Texto OCR (pode conter ruído):
\"\"\"{raw_text}\"\"\"

Campos pré-extraídos:
{json.dumps(pre_fields, ensure_ascii=False)}

Responda somente JSON com:
identificacao, vencimento (AAAA-MM-DD), mes_faturado, consumo_kwh (int), total (float),
icms_valor (float), pis_valor (float), cofins_valor (float), cip_valor (float).
"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "bot-faturas-afiado"
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0
    }
    try:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        return json.loads(content[start:end+1])
    except Exception:
        # sem internet / erro: volta o que tem
        out = pre_fields.copy()
        out["_llm_warning"] = "LLM indisponível; usando apenas OCR."
        return out

# ================== EXPORTS ==================
def write_csv(path, record: dict):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","template","processado_em"]
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists: w.writeheader()
        w.writerow({c: record.get(c) for c in cols})

def write_txt(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        for k,v in record.items(): f.write(f"{k}: {v}\n")

def write_json(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, record: dict):
    c = canvas.Canvas(path, pagesize=A4)
    w, h = A4
    y = h - 50
    c.setFont("Helvetica-Bold", 14); c.drawString(40, y, "Resumo da Fatura de Energia")
    y -= 30; c.setFont("Helvetica", 11)
    for k in ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
              "icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","template","processado_em"]:
        c.drawString(40, y, f"{k}: {record.get(k)}"); y -= 18
        if y < 60: c.showPage(); y = h - 50; c.setFont("Helvetica", 11)
    c.save()

# ================== PIPELINE ==================
def process_invoice(file, export_formats):
    if file is None:
        return "Envie um arquivo.", "", None

    img = load_first_page_as_rgb(file.name)
    img_bin = preprocess_for_ocr(img)

    tpl = detect_template(img_bin)
    if tpl:
        pre_fields = extract_zonal(img_bin, tpl)
        template_name = tpl["name"]
    else:
        pre_fields = extract_generic(img_bin)
        template_name = "generic"

    raw_text = ocr_any(img_bin, psm=6)
    cleaned = call_llm_cleanup(raw_text, pre_fields)

    agora = datetime.now().isoformat(timespec="seconds")
    rec = {
        "identificacao": cleaned.get("identificacao", pre_fields.get("identificacao")),
        "vencimento": cleaned.get("vencimento", pre_fields.get("vencimento")),
        "mes_faturado": cleaned.get("mes_faturado", pre_fields.get("mes_faturado")),
        "consumo_kwh": cleaned.get("consumo_kwh", pre_fields.get("consumo_kwh")),
        "total": cleaned.get("total", pre_fields.get("total")),
        "icms_valor": cleaned.get("icms_valor", pre_fields.get("icms_valor")),
        "pis_valor": cleaned.get("pis_valor", pre_fields.get("pis_valor")),
        "cofins_valor": cleaned.get("cofins_valor", pre_fields.get("cofins_valor")),
        "cip_valor": cleaned.get("cip_valor", pre_fields.get("cip_valor")),
        "arquivo_origem": os.path.basename(file.name),
        "template": template_name,
        "processado_em": agora
    }

    tmpdir = tempfile.mkdtemp(prefix="fatura_")
    outputs = []
    base = os.path.splitext(os.path.basename(file.name))[0]

    if "CSV" in export_formats:
        csv_path = os.path.join(tmpdir, "faturas.csv")
        write_csv(csv_path, rec); outputs.append(csv_path)
    if "TXT" in export_formats:
        txt_path = os.path.join(tmpdir, f"{base}_fatura.txt")
        write_txt(txt_path, rec); outputs.append(txt_path)
    if "JSON" in export_formats:
        json_path = os.path.join(tmpdir, f"{base}_fatura.json")
        write_json(json_path, rec); outputs.append(json_path)
    if "PDF" in export_formats:
        pdf_path = os.path.join(tmpdir, f"{base}_fatura.pdf")
        write_pdf(pdf_path, rec); outputs.append(pdf_path)

    return raw_text, json.dumps(rec, ensure_ascii=False, indent=2), outputs

# ================== UI ==================
with gr.Blocks(title="Bot de Faturas (Afiado)") as demo:
    gr.Markdown("## ⚡ Bot de Faturas — Zonal OCR + LLM (OpenRouter)\nSuporta Neoenergia 2013/2018/2021/2025 (NF3e). Exporta CSV/TXT/PDF/JSON.")

    file_in = gr.File(label="Fatura (PNG/JPG/PDF)", file_types=[".png",".jpg",".jpeg",".pdf"])
    export = gr.CheckboxGroup(choices=["CSV","TXT","PDF","JSON"], value=["CSV","JSON","PDF"], label="Exportar como")
    btn = gr.Button("Processar")

    raw_box = gr.Textbox(label="Texto OCR (bruto)", lines=12)
    json_box = gr.Textbox(label="Dados estruturados (JSON)", lines=12)
    files_out = gr.Files(label="Arquivos gerados (baixe aqui)")

    btn.click(process_invoice, inputs=[file_in, export], outputs=[raw_box, json_box, files_out])

if __name__ == "__main__":
    demo.launch()
