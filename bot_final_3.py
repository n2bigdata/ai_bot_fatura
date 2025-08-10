# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 22:22:25 2025

@author: José Antônio
"""

# app_streamlit.py — Bot faturas (EasyOCR + OpenRouter) SEM Gradio
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import io, re, json, csv, tempfile, base64
from datetime import datetime
from dateutil.parser import parse as dtparse

import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import fitz  # PyMuPDF
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import easyocr

MODEL = "openai/gpt-oss-20b:free"
API_KEY = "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"

# ---------- EasyOCR ----------
@st.cache_resource
def get_reader():
    return easyocr.Reader(['pt','en'], gpu=False, verbose=False)

# ---------- Templates ----------
TEMPLATE_2013 = {"name":"neoenergia_2013_brasilia",
 "anchors":{"header":[0.02,0.02,0.55,0.10],"pattern":r"NEOENERGIA\s+BRAS[IÍ]LIA"},
 "fields":{
    "identificacao":{"roi":[0.74,0.19,0.22,0.06],"regex":r"(\d[\d\.\-]+)"},
    "vencimento":{"roi":[0.39,0.22,0.20,0.06],"post":"date"},
    "consumo_kwh":{"roi":[0.60,0.22,0.20,0.06],"regex":r"(\d[\d\.]+)","post":"int"},
    "total":{"roi":[0.72,0.74,0.23,0.08],"post":"money"},
    "icms_valor":{"roi":[0.58,0.86,0.36,0.06],"regex":r"ICMS.*?([\d\.,]+)","post":"money"},
    "pis_valor":{"roi":[0.58,0.90,0.36,0.06],"regex":r"PIS.*?([\d\.,]+)","post":"money"},
    "cofins_valor":{"roi":[0.58,0.94,0.36,0.06],"regex":r"COFINS.*?([\d\.,]+)","post":"money"},
 }, "extras":{"cip_search_area":[0.50,0.58,0.45,0.22], "cip_regex":r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}}

TEMPLATE_2018 = {"name":"neoenergia_2018_segunda_via",
 "anchors":{"header":[0.02,0.03,0.55,0.10],"pattern":r"Neoenergia|NEOENERGIA"},
 "fields":{
    "identificacao":{"roi":[0.13,0.22,0.22,0.06],"regex":r"(\d[\d\.\-]+)"},
    "vencimento":{"roi":[0.72,0.18,0.24,0.07],"post":"date"},
    "consumo_kwh":{"roi":[0.52,0.45,0.42,0.06],"regex":r"(\d[\d\.]*)","post":"int"},
    "total":{"roi":[0.68,0.75,0.28,0.08],"post":"money"},
    "icms_valor":{"roi":[0.56,0.86,0.38,0.06],"regex":r"ICMS.*?([\d\.,]+)","post":"money"},
    "pis_valor":{"roi":[0.56,0.90,0.38,0.06],"regex":r"PIS.*?([\d\.,]+)","post":"money"},
    "cofins_valor":{"roi":[0.56,0.93,0.38,0.06],"regex":r"COFINS.*?([\d\.,]+)","post":"money"},
 }, "extras":{"cip_search_area":[0.52,0.57,0.40,0.18], "cip_regex":r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}}

TEMPLATE_2021 = {"name":"neoenergia_2021_azul",
 "anchors":{"header":[0.02,0.03,0.55,0.10],"pattern":r"NEOENERGIA\s+BRAS[IÍ]LIA"},
 "fields":{
    "identificacao":{"roi":[0.18,0.27,0.26,0.06],"regex":r"(\d[\d\.\-]+)"},
    "vencimento":{"roi":[0.74,0.24,0.22,0.07],"post":"date"},
    "consumo_kwh":{"roi":[0.52,0.38,0.35,0.05],"regex":r"(\d[\d\.]+)","post":"int"},
    "total":{"roi":[0.73,0.74,0.23,0.08],"post":"money"},
    "icms_valor":{"roi":[0.56,0.86,0.38,0.06],"regex":r"ICMS.*?([\d\.,]+)","post":"money"},
    "pis_valor":{"roi":[0.56,0.90,0.38,0.06],"regex":r"PIS.*?([\d\.,]+)","post":"money"},
    "cofins_valor":{"roi":[0.56,0.93,0.38,0.06],"regex":r"COFINS.*?([\d\.,]+)","post":"money"},
 }, "extras":{"cip_search_area":[0.52,0.58,0.42,0.22], "cip_regex":r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}}

TEMPLATE_2025_NF3E = {"name":"neoenergia_2025_nf3e_verde",
 "anchors":{"header":[0.02,0.04,0.60,0.10],"pattern":r"Neoenergia\s+Brasilia|NF3E|Chave de acesso"},
 "fields":{
    "identificacao":{"roi":[0.41,0.14,0.20,0.06],"regex":r"(\d[\d\.\-]+)"},
    "vencimento":{"roi":[0.74,0.21,0.22,0.06],"post":"date"},
    "consumo_kwh":{"roi":[0.10,0.62,0.80,0.12],"regex":r"CONSUMO.*?(\d{2,})","post":"int"},
    "total":{"roi":[0.17,0.21,0.18,0.06],"post":"money"},
    "icms_valor":{"roi":[0.62,0.76,0.33,0.08],"regex":r"ICMS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
    "pis_valor":{"roi":[0.62,0.76,0.33,0.08],"regex":r"PIS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
    "cofins_valor":{"roi":[0.62,0.76,0.33,0.08],"regex":r"COFINS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
 }, "extras":{"cip_search_area":[0.10,0.70,0.80,0.10], "cip_regex":r"CONTRIBU.*I.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"}}

TEMPLATES = [TEMPLATE_2025_NF3E, TEMPLATE_2021, TEMPLATE_2018, TEMPLATE_2013]

# ---------- Helpers ----------
def load_first_page_as_rgb(file) -> Image.Image:
    name = file.name if hasattr(file, "name") else "upload"
    data = file.read() if hasattr(file, "read") else file
    ext = os.path.splitext(name)[1].lower()
    if ext in (".png",".jpg",".jpeg",".webp"):
        return Image.open(io.BytesIO(data)).convert("RGB")
    if ext == ".pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=300, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    raise RuntimeError("Formato não suportado.")

def pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"))

def crop_rel(np_img: np.ndarray, roi_rel):
    h,w = np_img.shape[:2]
    x,y,ww,hh = roi_rel
    x1,y1,x2,y2 = int(x*w), int(y*h), int((x+ww)*w), int((y+hh)*h)
    x1,y1 = max(0,x1), max(0,y1)
    x2,y2 = min(w,x2), min(h,y2)
    return np_img[y1:y2, x1:x2]

def easy_text(np_img: np.ndarray) -> str:
    reader = get_reader()
    lines = reader.readtext(np_img, detail=0, paragraph=True)
    if isinstance(lines,list):
        return "\n".join([ln if isinstance(ln,str) else " ".join(ln) for ln in lines]).strip()
    return str(lines)

def easy_text_roi(np_img: np.ndarray, roi_rel) -> str:
    return easy_text(crop_rel(np_img, roi_rel))

def to_money(s):
    if not s: return None
    s = re.sub(r"[^\d,\.]", "", s)
    if not s: return None
    s = s.replace(".","").replace(",",".")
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

def postproc(v, kind):
    if kind=="money": return to_money(v)
    if kind=="int":   return to_int(v)
    if kind=="date":  return to_date(v)
    return v

def detect_template(np_img: np.ndarray):
    for tpl in TEMPLATES:
        header = tpl["anchors"]["header"]
        if re.search(tpl["anchors"]["pattern"], easy_text_roi(np_img, header), re.I):
            return tpl
    return None

def extract_zonal(np_img: np.ndarray, tpl: dict) -> dict:
    d = {}
    for k,meta in tpl["fields"].items():
        raw = easy_text_roi(np_img, meta["roi"])
        if "regex" in meta:
            m = re.search(meta["regex"], raw, re.I|re.S)
            raw = m.group(1) if m else raw
        if "post" in meta:
            raw = postproc(raw, meta["post"])
        d[k] = raw
    extras = tpl.get("extras",{})
    if extras:
        area, rgx = extras.get("cip_search_area"), extras.get("cip_regex")
        if area and rgx:
            chunk = easy_text_roi(np_img, area)
            m = re.search(rgx, chunk, re.I|re.S)
            d["cip_valor"] = to_money(m.group(1)) if m else None
    return d

def extract_generic(np_img: np.ndarray) -> dict:
    full = easy_text(np_img)
    d = {}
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
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages":[{"role":"system","content":system},{"role":"user","content":prompt}], "temperature":0.0}
    try:
        r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        start, end = content.find("{"), content.rfind("}")
        return json.loads(content[start:end+1])
    except Exception:
        out = pre_fields.copy()
        out["_llm_warning"] = "LLM indisponível; usando apenas OCR."
        return out

def write_csv(path, record):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","template","processado_em"]
    import os, csv
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists: w.writeheader()
        w.writerow({c: record.get(c) for c in cols})

def write_txt(path, record):
    with open(path, "w", encoding="utf-8") as f:
        for k,v in record.items(): f.write(f"{k}: {v}\n")

def write_json(path, record):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, record):
    c = canvas.Canvas(path, pagesize=A4)
    w,h = A4; y = h-50
    c.setFont("Helvetica-Bold",14); c.drawString(40,y,"Resumo da Fatura de Energia")
    y -= 30; c.setFont("Helvetica",11)
    for k in ["identificacao","vencimento","mes_faturado","consumo_kwh","total","icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","template","processado_em"]:
        c.drawString(40,y,f"{k}: {record.get(k)}"); y -= 18
        if y < 60: c.showPage(); y = h-50; c.setFont("Helvetica",11)
    c.save()

def bdownload(path, label):
    with open(path,"rb") as f:
        st.download_button(label, f, file_name=os.path.basename(path), mime="application/octet-stream")

# ---------- UI ----------
st.set_page_config(page_title="Bot Faturas (EasyOCR)", layout="wide")
st.title("⚡ Bot de Faturas — EasyOCR + LLM (OpenRouter)")
file = st.file_uploader("Fatura (PNG/JPG/PDF)", type=["png","jpg","jpeg","pdf"])
export_opts = st.multiselect("Exportar como", ["CSV","TXT","PDF","JSON"], default=["CSV","JSON","PDF"])

if st.button("Processar") and file:
    try:
        pil = load_first_page_as_rgb(file)
        np_img = pil_to_rgb(pil)

        tpl = detect_template(np_img)
        pre = extract_zonal(np_img, tpl) if tpl else extract_generic(np_img)
        tpl_name = tpl["name"] if tpl else "generic"

        raw_text = easy_text(np_img)
        cleaned = call_llm_cleanup(raw_text, pre)

        agora = datetime.now().isoformat(timespec="seconds")
        rec = {
            "identificacao": cleaned.get("identificacao", pre.get("identificacao")),
            "vencimento": cleaned.get("vencimento", pre.get("vencimento")),
            "mes_faturado": cleaned.get("mes_faturado", pre.get("mes_faturado")),
            "consumo_kwh": cleaned.get("consumo_kwh", pre.get("consumo_kwh")),
            "total": cleaned.get("total", pre.get("total")),
            "icms_valor": cleaned.get("icms_valor", pre.get("icms_valor")),
            "pis_valor": cleaned.get("pis_valor", pre.get("pis_valor")),
            "cofins_valor": cleaned.get("cofins_valor", pre.get("cofins_valor")),
            "cip_valor": cleaned.get("cip_valor", pre.get("cip_valor")),
            "arquivo_origem": file.name,
            "template": tpl_name,
            "processado_em": agora
        }

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Texto OCR")
            st.text_area("OCR bruto", raw_text, height=300)
        with col2:
            st.subheader("Dados (JSON)")
            st.json(rec)

        tmpdir = tempfile.mkdtemp(prefix="fatura_")
        base = os.path.splitext(file.name)[0]
        if "CSV" in export_opts:
            csvp = os.path.join(tmpdir, "faturas.csv"); write_csv(csvp, rec); bdownload(csvp, "Baixar CSV")
        if "TXT" in export_opts:
            txtp = os.path.join(tmpdir, f"{base}_fatura.txt"); write_txt(txtp, rec); bdownload(txtp, "Baixar TXT")
        if "JSON" in export_opts:
            jsonp = os.path.join(tmpdir, f"{base}_fatura.json"); write_json(jsonp, rec); bdownload(jsonp, "Baixar JSON")
        if "PDF" in export_opts:
            pdfp = os.path.join(tmpdir, f"{base}_fatura.pdf"); write_pdf(pdfp, rec); bdownload(pdfp, "Baixar PDF")

    except Exception as e:
        st.error(f"Falhou: {e}")

