# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 23:30:39 2025

@author: José Antônio
"""

# bot_faturas.py
# -----------------------------------------------------------
# Bot de Faturas — EasyOCR + LLM (OpenRouter) + Streamlit
# Suporta Neoenergia (2013, 2018, 2021, 2025/NF3e)
# Exporta CSV, TXT, PDF, JSON. Formatação PT-BR.
# -----------------------------------------------------------

import os, io, re, json, csv, tempfile, math, time
from datetime import datetime
from dateutil.parser import parse as dtparse

# Workarounds p/ Windows + OpenMP
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import streamlit as st
import numpy as np
import requests
import cv2
from PIL import Image
import fitz  # PyMuPDF
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import easyocr


# ================== CONFIG ==================
MODEL = "openai/gpt-oss-20b:free"
API_KEY = os.getenv("OPENROUTER_API_KEY", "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")

# ================== STREAMLIT UI ==================
st.set_page_config(page_title="Bot de Faturas (EasyOCR)", page_icon="⚡", layout="wide")
st.title("⚡ Bot de Faturas — EasyOCR + LLM (OpenRouter)")

# ================== UTIL: formatação BR ==================
def format_br_money(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    try:
        v = float(v)
    except:
        return str(v)
    s = f"{v:,.2f}"                 # 1,234,567.89
    return s.replace(",", "X").replace(".", ",").replace("X", ".")

def format_br_int(n):
    if n is None:
        return ""
    try:
        n = int(n)
    except:
        return str(n)
    s = f"{n:,}"                    # 1,234,567
    return s.replace(",", ".")

# ================== OCR: Reader cacheado ==================
@st.cache_resource(show_spinner=False)
def get_reader():
    # pt + en; se tiver GPU e quiser: gpu=True
    return easyocr.Reader(['pt', 'en'], gpu=False, verbose=False)

# ================== PDF/IMG helpers ==================
def pdf_first_page_to_pil(path, dpi=220):
    doc = fitz.open(path)
    try:
        page = doc.load_page(0)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()

def load_first_page_as_rgb(path: str) -> Image.Image:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        return Image.open(path).convert("RGB")
    if ext == ".pdf":
        return pdf_first_page_to_pil(path, dpi=220)
    raise RuntimeError("Formato não suportado (PNG/JPG/PDF).")

def pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"))

def crop_rel(np_img: np.ndarray, roi_rel):
    h, w = np_img.shape[:2]
    x,y,ww,hh = roi_rel
    x1,y1,x2,y2 = int(x*w), int(y*h), int((x+ww)*w), int((y+hh)*h)
    x1,y1 = max(0,x1), max(0,y1)
    x2,y2 = min(w,x2), min(h,y2)
    return np_img[y1:y2, x1:x2]

# ================== EasyOCR wrappers ==================
def easy_text(np_img: np.ndarray) -> str:
    reader = get_reader()
    lines = reader.readtext(np_img, detail=0, paragraph=True)
    if isinstance(lines, list):
        return "\n".join([ln if isinstance(ln,str) else " ".join(ln) for ln in lines]).strip()
    return str(lines)

def easy_text_roi(np_img: np.ndarray, roi_rel) -> str:
    crop = crop_rel(np_img, roi_rel)
    return easy_text(crop)

# ================== pós-processamento ==================
def to_money(s):
    if not s: return None
    s = re.sub(r"[^\d,\.]", "", s)
    if not s: return None
    # aceita "1.234,56" ou "1234,56" ou "1234.56"
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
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

# ================== Templates (4 modelos) ==================
TEMPLATE_2013 = {
    "name": "neoenergia_2013_brasilia",
    "anchors": {"header":[0.02,0.02,0.55,0.10], "pattern": r"NEOENERGIA\s+BRAS[IÍ]LIA"},
    "fields": {
        "identificacao":{"roi":[0.74,0.19,0.22,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":   {"roi":[0.39,0.22,0.20,0.06], "post":"date"},
        "consumo_kwh":  {"roi":[0.60,0.22,0.20,0.06], "regex": r"(\d[\d\.]+)","post":"int"},
        "total":        {"roi":[0.72,0.74,0.23,0.08], "post":"money"},
        "icms_valor":   {"roi":[0.58,0.86,0.36,0.06], "regex": r"ICMS.*?([\d\.,]+)","post":"money"},
        "pis_valor":    {"roi":[0.58,0.90,0.36,0.06], "regex": r"PIS.*?([\d\.,]+)","post":"money"},
        "cofins_valor": {"roi":[0.58,0.94,0.36,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras":{"cip_search_area":[0.50,0.58,0.45,0.22], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}
}

TEMPLATE_2018 = {
    "name":"neoenergia_2018_segunda_via",
    "anchors":{"header":[0.02,0.03,0.55,0.10], "pattern": r"Neoenergia|NEOENERGIA"},
    "fields":{
        "identificacao":{"roi":[0.13,0.22,0.22,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":   {"roi":[0.72,0.18,0.24,0.07], "post":"date"},
        "consumo_kwh":  {"roi":[0.52,0.45,0.42,0.06], "regex": r"(\d[\d\.]*)","post":"int"},
        "total":        {"roi":[0.68,0.75,0.28,0.08], "post":"money"},
        "icms_valor":   {"roi":[0.56,0.86,0.38,0.06], "regex": r"ICMS.*?([\d\.,]+)","post":"money"},
        "pis_valor":    {"roi":[0.56,0.90,0.38,0.06], "regex": r"PIS.*?([\d\.,]+)","post":"money"},
        "cofins_valor": {"roi":[0.56,0.93,0.38,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras":{"cip_search_area":[0.52,0.57,0.40,0.18], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}
}

TEMPLATE_2021 = {
    "name":"neoenergia_2021_azul",
    "anchors":{"header":[0.02,0.03,0.55,0.10], "pattern": r"NEOENERGIA\s+BRAS[IÍ]LIA"},
    "fields":{
        "identificacao":{"roi":[0.18,0.27,0.26,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":   {"roi":[0.74,0.24,0.22,0.07], "post":"date"},
        "consumo_kwh":  {"roi":[0.52,0.38,0.35,0.05], "regex": r"(\d[\d\.]+)","post":"int"},
        "total":        {"roi":[0.73,0.74,0.23,0.08], "post":"money"},
        "icms_valor":   {"roi":[0.56,0.86,0.38,0.06], "regex": r"ICMS.*?([\d\.,]+)","post":"money"},
        "pis_valor":    {"roi":[0.56,0.90,0.38,0.06], "regex": r"PIS.*?([\d\.,]+)","post":"money"},
        "cofins_valor": {"roi":[0.56,0.93,0.38,0.06], "regex": r"COFINS.*?([\d\.,]+)","post":"money"},
    },
    "extras":{"cip_search_area":[0.52,0.58,0.42,0.22], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?([\d\.,]+)"}
}

TEMPLATE_2025_NF3E = {
    "name":"neoenergia_2025_nf3e_verde",
    "anchors":{"header":[0.02,0.04,0.60,0.10], "pattern": r"Neoenergia\s+Brasilia|NF3E|Chave de acesso"},
    "fields":{
        "identificacao":{"roi":[0.41,0.14,0.20,0.06], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":   {"roi":[0.74,0.21,0.22,0.06], "post":"date"},
        "consumo_kwh":  {"roi":[0.10,0.62,0.80,0.12], "regex": r"CONSUMO.*?(\d{2,})","post":"int"},
        "total":        {"roi":[0.17,0.21,0.18,0.06], "post":"money"},
        "icms_valor":   {"roi":[0.62,0.76,0.33,0.08], "regex": r"ICMS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
        "pis_valor":    {"roi":[0.62,0.76,0.33,0.08], "regex": r"PIS.*?(\d{1,3}[\.\d]*,\d{2})", "post":"money"},
        "cofins_valor": {"roi":[0.62,0.76,0.33,0.08], "regex": r"COFINS.*?(\d{1,3}[\.\d]*,\d{2})","post":"money"},
    },
    "extras":{"cip_search_area":[0.10,0.70,0.80,0.10], "cip_regex": r"CONTRIBU.*I.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"}
}

TEMPLATES = [TEMPLATE_2025_NF3E, TEMPLATE_2021, TEMPLATE_2018, TEMPLATE_2013]

# ================== Template engine ==================
def detect_template(np_img: np.ndarray):
    for tpl in TEMPLATES:
        header = tpl["anchors"]["header"]
        pattern = tpl["anchors"]["pattern"]
        text = easy_text_roi(np_img, header)
        if re.search(pattern, text, re.I):
            return tpl
    return None

def postproc(val, kind):
    if kind == "money": return to_money(val)
    if kind == "int":   return to_int(val)
    if kind == "date":  return to_date(val)
    return val

def extract_zonal(np_img: np.ndarray, tpl: dict) -> dict:
    data = {}
    for k, meta in tpl["fields"].items():
        raw = easy_text_roi(np_img, meta["roi"])
        if "regex" in meta:
            m = re.search(meta["regex"], raw, re.I|re.S)
            raw = m.group(1) if m else raw
        if "post" in meta:
            raw = postproc(raw, meta["post"])
        data[k] = raw
    # CIP
    extras = tpl.get("extras",{})
    if extras:
        area = extras.get("cip_search_area")
        rgx  = extras.get("cip_regex")
        if area and rgx:
            chunk = easy_text_roi(np_img, area)
            m = re.search(rgx, chunk, re.I|re.S)
            data["cip_valor"] = to_money(m.group(1)) if m else None
    return data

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
    d["identificacao"] = text(r"(?:Identifica\w*|C[ÓO]DIGO\s+DO\s+CLIENTE)[^\d]*(\d[\d\.\-]+)")
    d["consumo_kwh"] = to_int(text(r"(?:Total\s*kWh\s*faturado|Consumo\s+medido.*kWh|CONSUMO\s+ATIVO).*?(\d{3,})"))
    d["icms_valor"] = money(r"\bICMS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["pis_valor"] = money(r"\bPIS(?:/PASEP)?\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["cofins_valor"] = money(r"\bCOFINS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["cip_valor"] = money(r"CONTRIBU[IÍ]?[CÇ][AÃ]O\s+DE\s+I.*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    return d

# ================== LLM (limpeza opcional) ==================
def call_llm_cleanup(raw_text: str, pre_fields: dict):
    system = ("Você normaliza dados de faturas de energia brasileiras. "
              "Recebe texto OCR + campos pré-extraídos e devolve APENAS JSON limpo/completado. "
              "Use null se não tiver certeza.")
    prompt = f"""
Texto OCR (pode conter ruído):
\"\"\"{raw_text}\"\"\""

Campos pré-extraídos (use como base):
{json.dumps(pre_fields, ensure_ascii=False)}

Responda somente JSON com:
identificacao, vencimento (AAAA-MM-DD), mes_faturado, consumo_kwh (int), total (float),
icms_valor (float), pis_valor (float), cofins_valor (float), cip_valor (float).
"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "bot-faturas-easyocr"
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
        out = pre_fields.copy()
        out["_llm_warning"] = "LLM indisponível; usando só OCR."
        return out

# ================== Exports ==================
def write_csv(path, record: dict):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor",
            "arquivo_origem","template","processado_em"]
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists: w.writeheader()
        w.writerow({c: record.get(c) for c in cols})

def write_txt(path, rec):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Identificação: {rec.get('identificacao','')}\n")
        f.write(f"Vencimento: {rec.get('vencimento','')}\n")
        f.write(f"Mês faturado: {rec.get('mes_faturado','')}\n")
        f.write(f"Consumo (kWh): {format_br_int(rec.get('consumo_kwh'))}\n")
        f.write(f"Total (R$): {format_br_money(rec.get('total'))}\n")
        f.write(f"ICMS (R$): {format_br_money(rec.get('icms_valor'))}\n")
        f.write(f"PIS (R$): {format_br_money(rec.get('pis_valor'))}\n")
        f.write(f"COFINS (R$): {format_br_money(rec.get('cofins_valor'))}\n")
        f.write(f"CIP (R$): {format_br_money(rec.get('cip_valor'))}\n")
        f.write(f"Arquivo: {rec.get('arquivo_origem','')}\n")
        f.write(f"Template: {rec.get('template','')}\n")
        f.write(f"Processado em: {rec.get('processado_em','')}\n")

def write_json(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, rec):
    c = canvas.Canvas(path, pagesize=A4)
    w, h = A4
    y = h - 40
    c.setFont("Helvetica-Bold", 14); c.drawString(40, y, "Resumo da Fatura de Energia"); y -= 28
    c.setFont("Helvetica", 11)
    items = [
        ("Identificação", rec.get("identificacao","")),
        ("Vencimento", rec.get("vencimento","")),
        ("Mês faturado", rec.get("mes_faturado","")),
        ("Consumo (kWh)", format_br_int(rec.get("consumo_kwh"))),
        ("Total (R$)", format_br_money(rec.get("total"))),
        ("ICMS (R$)", format_br_money(rec.get("icms_valor"))),
        ("PIS (R$)", format_br_money(rec.get("pis_valor"))),
        ("COFINS (R$)", format_br_money(rec.get("cofins_valor"))),
        ("CIP (R$)", format_br_money(rec.get("cip_valor"))),
        ("Arquivo", rec.get("arquivo_origem","")),
        ("Template", rec.get("template","")),
        ("Processado em", rec.get("processado_em","")),
    ]
    for k,v in items:
        c.drawString(40, y, f"{k}: {v}"); y -= 17
        if y < 60: c.showPage(); y = h - 40; c.setFont("Helvetica", 11)
    c.save()

def export_all(rec, original_name, export_formats):
    tmpdir = tempfile.mkdtemp(prefix="fatura_")
    out_paths = []
    base = os.path.splitext(os.path.basename(original_name))[0]

    if "CSV" in export_formats:
        csv_path = os.path.join(tmpdir, "faturas.csv")
        write_csv(csv_path, rec); out_paths.append(csv_path)
    if "TXT" in export_formats:
        txt_path = os.path.join(tmpdir, f"{base}_fatura.txt")
        write_txt(txt_path, rec); out_paths.append(txt_path)
    if "JSON" in export_formats:
        json_path = os.path.join(tmpdir, f"{base}_fatura.json")
        write_json(json_path, rec); out_paths.append(json_path)
    if "PDF" in export_formats:
        pdf_path = os.path.join(tmpdir, f"{base}_fatura.pdf")
        write_pdf(pdf_path, rec); out_paths.append(pdf_path)

    return out_paths

# ================== Pipeline (com barra de progresso) ==================
def process_one(uploaded_file, export_formats):
    status = st.status("Pronto para processar…", expanded=True)
    pbar = st.progress(0.0)
    step, total = 0, 8
    def tick(msg):
        nonlocal step
        step += 1
        status.update(label=msg)
        pbar.progress(min(1.0, step/total))

    try:
        if uploaded_file is None:
            st.warning("Envie uma fatura (PDF/JPG/PNG).")
            return

        tick("1/8 Salvando arquivo...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        tick("2/8 Convertendo PDF → imagem (se necessário)...")
        img_pil = load_first_page_as_rgb(tmp_path)
        np_img = pil_to_rgb(img_pil)

        tick("3/8 Detectando template…")
        tpl = detect_template(np_img)
        if tpl:
            pre_fields = extract_zonal(np_img, tpl)
            template_name = tpl["name"]
        else:
            pre_fields = extract_generic(np_img)
            template_name = "generic"

        tick("4/8 OCR (texto completo)…")
        full_text = easy_text(np_img)

        tick("5/8 Limpeza/Completação (LLM OpenRouter)…")
        cleaned = call_llm_cleanup(full_text, pre_fields)

        tick("6/8 Montando registro em PT-BR…")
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
            "arquivo_origem": uploaded_file.name,
            "template": template_name,
            "processado_em": agora
        }

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Dados estruturados")
            st.write({
                "Identificação": rec["identificacao"],
                "Vencimento": rec["vencimento"],
                "Mês faturado": rec["mes_faturado"],
                "Consumo (kWh)": format_br_int(rec["consumo_kwh"]),
                "Total (R$)": format_br_money(rec["total"]),
                "ICMS (R$)": format_br_money(rec["icms_valor"]),
                "PIS (R$)": format_br_money(rec["pis_valor"]),
                "COFINS (R$)": format_br_money(rec["cofins_valor"]),
                "CIP (R$)": format_br_money(rec["cip_valor"]),
                "Template": rec["template"]
            })
        with col2:
            st.subheader("OCR (bruto)")
            st.text_area("Texto capturado", full_text, height=300)

        tick("7/8 Gerando arquivos…")
        out_paths = export_all(rec, uploaded_file.name, export_formats)

        tick("8/8 Concluído ✅")
        status.update(state="complete")

        st.success("Arquivos prontos:")
        for p in out_paths:
            st.download_button("Baixar " + os.path.basename(p),
                               data=open(p, "rb").read(),
                               file_name=os.path.basename(p),
                               mime="application/octet-stream")

    except Exception as e:
        status.update(state="error")
        st.error(f"Falha ao processar: {e}")
        st.exception(e)

# ================== UI (entrada/ação) ==================
file = st.file_uploader("Fatura (PNG/JPG/PDF)", type=["png","jpg","jpeg","pdf"])
export_opts = st.multiselect("Exportar como", ["CSV","TXT","PDF","JSON"], default=["CSV","JSON","PDF"])
if st.button("Processar", type="primary"):
    process_one(file, export_opts)
