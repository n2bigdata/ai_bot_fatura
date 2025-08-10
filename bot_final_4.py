# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 23:07:07 2025

@author: José Antônio
"""

# bot_final_3.py — Streamlit + EasyOCR + OpenRouter
# Ajustes: barra de progresso, PDF robusto, templates/regex, format BR
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import io, re, json, csv, tempfile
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
import time
import math

# —— NÚMEROS EM PT-BR (sem depender de locale do SO) ——
def format_br_money(v):
    if v is None or (isinstance(v, float) and math.isnan(v)): 
        return ""
    try:
        v = float(v)
    except:
        return str(v)
    s = f"{v:,.2f}"              # 1,234,567.89
    return s.replace(",", "X").replace(".", ",").replace("X", ".")

def format_br_int(n):
    if n is None:
        return ""
    try:
        n = int(n)
    except:
        return str(n)
    s = f"{n:,}"                 # 1,234,567
    return s.replace(",", ".")

# —— PDF -> imagem (seguro, sem travar) ——
def pdf_first_page_to_pil(path, dpi=220):
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    try:
        page = doc.load_page(0)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()

# ======= CONFIG LLM =======
MODEL = "openai/gpt-oss-20b:free"
API_KEY = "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"

# ======= EasyOCR =======
@st.cache_resource
def get_reader():
    return easyocr.Reader(['pt','en'], gpu=False, verbose=False)

# ======= Helpers =======
def br_money(v):
    if v is None: return ""
    try:
        return f"{float(v):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except:
        return ""

def br_int(v):
    if v is None: return ""
    try:
        return f"{int(v):,}".replace(",", ".")
    except:
        return ""

def to_money(s):
    if not s: return None
    s = re.sub(r"[^\d,\.]", "", str(s))
    if not s: return None
    s = s.replace(".", "").replace(",", ".")
    try: return float(s)
    except: return None

def to_int(s):
    if not s: return None
    m = re.search(r"(\d[\d\.]*)", str(s))
    if not m: return None
    try: return int(m.group(1).replace(".",""))
    except: return None

def to_date(s):
    if not s: return None
    try: return dtparse(str(s), dayfirst=True).date().isoformat()
    except: return None

def clamp_money(x, total):
    if x is None: return None
    if total is not None:
        if x < 0: return None
        if x > total * 1.1:  # evita valores absurdos
            return None
    return round(float(x), 2)



def load_first_page_as_rgb(file) -> Image.Image:
    # file pode ser UploadedFile (Streamlit) ou bytes
    if hasattr(file, "seek"):
        try:
            file.seek(0)
        except Exception:
            pass
    name = getattr(file, "name", "upload")
    data = file.read() if hasattr(file, "read") else file
    ext = os.path.splitext(name)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        return Image.open(io.BytesIO(data)).convert("RGB")
    if ext == ".pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=300, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    raise RuntimeError("Formato não suportado (PNG/JPG/PDF).")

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
    if isinstance(lines, list):
        return "\n".join([ln if isinstance(ln,str) else " ".join(ln) for ln in lines]).strip()
    return str(lines)

def easy_text_roi(np_img: np.ndarray, roi_rel) -> str:
    return easy_text(crop_rel(np_img, roi_rel))

# ======= Templates (ROIs refinadas) =======
TEMPLATE_2013 = {
    "name":"neoenergia_2013_brasilia",
    "anchors":{"header":[0.02,0.02,0.55,0.10], "pattern": r"\bNEOENERGIA\s+BRAS[IÍ]LIA\b"},
    "fields":{
        "identificacao":{"roi":[0.73,0.14,0.24,0.08], "regex": r"\b(\d{3}\.\d{3}-\d)\b"},
        "vencimento":{"roi":[0.36,0.20,0.24,0.08], "post":"date"},
        "consumo_kwh":{"roi":[0.58,0.20,0.22,0.08], "regex": r"\b(\d{5,6})\b","post":"int"},
        "total":{"roi":[0.72,0.73,0.23,0.09], "post":"money"},
    },
    "extras":{
        "icms_area":[0.53,0.84,0.40,0.14],
        "pis_area":[0.53,0.84,0.40,0.14],
        "cofins_area":[0.53,0.84,0.40,0.14],
        "impostos_regex": {
            "icms": r"(?:Valor total de ICMS|ICMS inclu[ií]do no valor da tarifa).*?(\d{1,3}(?:\.\d{3})*,\d{2})",
            "pis": r"Valor\s+PIS(?:/PASEP)?\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})",
            "cofins": r"Valor\s+COFINS\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})"
        },
        "cip_search_area":[0.48,0.52,0.46,0.22], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
    }
}

TEMPLATE_2018 = {
    "name":"neoenergia_2018_segunda_via",
    "anchors":{"header":[0.02,0.03,0.55,0.10], "pattern": r"\bNeoenergia\b|\bNEOENERGIA\b"},
    "fields":{
        "identificacao":{"roi":[0.13,0.21,0.25,0.07], "regex": r"\b(\d{3}\.\d{3}-\d)\b"},
        "vencimento":{"roi":[0.72,0.17,0.24,0.08], "post":"date"},
        "consumo_kwh":{"roi":[0.50,0.43,0.45,0.08], "regex": r"(\d{4,6})","post":"int"},
        "total":{"roi":[0.68,0.74,0.28,0.09], "post":"money"},
    },
    "extras":{
        "icms_area":[0.55,0.85,0.40,0.14],
        "pis_area":[0.55,0.85,0.40,0.14],
        "cofins_area":[0.55,0.85,0.40,0.14],
        "impostos_regex": {
            "icms": r"(?:Valor total de ICMS|ICMS inclu[ií]do no valor da tarifa).*?(\d{1,3}(?:\.\d{3})*,\d{2})",
            "pis": r"Valor\s+PIS(?:/PASEP)?\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})",
            "cofins": r"Valor\s+COFINS\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})"
        },
        "cip_search_area":[0.50,0.55,0.44,0.20], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
    }
}

TEMPLATE_2021 = {
    "name":"neoenergia_2021_azul",
    "anchors":{"header":[0.02,0.03,0.55,0.10], "pattern": r"\bNEOENERGIA\s+BRAS[IÍ]LIA\b"},
    "fields":{
        "identificacao":{"roi":[0.17,0.26,0.26,0.08], "regex": r"\b(\d{3}\.\d{3}-\d)\b"},
        "vencimento":{"roi":[0.70,0.22,0.26,0.10], "post":"date"},
        "consumo_kwh":{"roi":[0.50,0.36,0.40,0.07], "regex": r"\b(\d{4,6})\b","post":"int"},
        "total":{"roi":[0.72,0.72,0.24,0.10], "post":"money"},
    },
    "extras":{
        "icms_area":[0.53,0.84,0.40,0.14],
        "pis_area":[0.53,0.84,0.40,0.14],
        "cofins_area":[0.53,0.84,0.40,0.14],
        "impostos_regex": {
            "icms": r"(?:Valor total de ICMS|ICMS inclu[ií]do no valor da tarifa).*?(\d{1,3}(?:\.\d{3})*,\d{2})",
            "pis": r"PIS(?:/PASEP)?\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})",
            "cofins": r"COFINS\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})"
        },
        "cip_search_area":[0.50,0.54,0.44,0.22], "cip_regex": r"CONTRIBU.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
    }
}

TEMPLATE_2025_NF3E = {
    "name":"neoenergia_2025_nf3e_verde",
    "anchors":{"header":[0.02,0.04,0.60,0.10], "pattern": r"\bNF3E\b|\bChave de acesso\b"},
    "fields":{
        "identificacao":{"roi":[0.42,0.12,0.22,0.07], "regex": r"\b(\d{3}\.\d{3}-\d)\b"},
        "vencimento":{"roi":[0.72,0.19,0.24,0.08], "post":"date"},
        "consumo_kwh":{"roi":[0.09,0.60,0.82,0.14], "regex": r"\b(\d{4,6})\b", "post":"int"},
        "total":{"roi":[0.15,0.19,0.20,0.08], "post":"money"},
    },
    "extras":{
        "icms_area":[0.60,0.74,0.36,0.10],
        "pis_area":[0.60,0.74,0.36,0.10],
        "cofins_area":[0.60,0.74,0.36,0.10],
        "impostos_regex": {
            "icms": r"\bICMS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})",
            "pis": r"\bPIS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})",
            "cofins": r"\bCOFINS\b.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
        },
        "cip_search_area":[0.10,0.70,0.80,0.10], "cip_regex": r"CONTRIBU.*I.*P[UÚ]BLICA.*?(\d{1,3}(?:\.\d{3})*,\d{2})"
    }
}

# ordem revisada: evita falsos-positivos
TEMPLATES = [TEMPLATE_2021, TEMPLATE_2018, TEMPLATE_2013, TEMPLATE_2025_NF3E]

# ======= Engine =======
def detect_template(np_img: np.ndarray):
    for tpl in TEMPLATES:
        header = tpl["anchors"]["header"]
        text = easy_text_roi(np_img, header)
        if re.search(tpl["anchors"]["pattern"], text, re.I):
            return tpl
    return None

def extract_impostos(np_img: np.ndarray, tpl: dict, total_val):
    out = {"icms_valor": None, "pis_valor": None, "cofins_valor": None}
    ex = tpl.get("extras", {})
    if not ex: return out
    reg = ex.get("impostos_regex", {})
    area = ex.get("icms_area")
    if area:
        chunk = easy_text_roi(np_img, area)
        # ICMS pode aparecer em 2 formatos — pega o maior
        ic1 = re.search(reg.get("icms",""), chunk, re.I|re.S)
        ic_val = to_money(ic1.group(1)) if ic1 else None
        out["icms_valor"] = clamp_money(ic_val, total_val)
    # PIS/COFINS
    for k, akey in [("pis_valor","pis_area"),("cofins_valor","cofins_area")]:
        area = ex.get(akey)
        if not area: continue
        chunk = easy_text_roi(np_img, area)
        rx = reg.get("pis") if "pis" in k else reg.get("cofins")
        m = re.search(rx or "", chunk, re.I|re.S)
        val = to_money(m.group(1)) if m else None
        out[k] = clamp_money(val, total_val)
    # CIP
    area = ex.get("cip_search_area"); rgx = ex.get("cip_regex")
    if area and rgx:
        m = re.search(rgx, easy_text_roi(np_img, area), re.I|re.S)
        out["cip_valor"] = clamp_money(to_money(m.group(1)) if m else None, total_val)
    return out

def extract_zonal(np_img: np.ndarray, tpl: dict) -> dict:
    d = {}
    for k,meta in tpl["fields"].items():
        raw = easy_text_roi(np_img, meta["roi"])
        # Consumo: escolhe o maior número de 4–6 dígitos na ROI
        if k == "consumo_kwh":
            nums = [int(x.replace(".","")) for x in re.findall(r"\b\d{4,6}\b", raw)]
            if nums:
                raw = str(max(nums))
        if "regex" in meta:
            m = re.search(meta["regex"], raw, re.I|re.S)
            raw = m.group(1) if m else raw
        if "post" in meta:
            raw = {"money":to_money, "int":to_int, "date":to_date}[meta["post"]](raw)
        d[k] = raw
    # impostos + CIP
    imp = extract_impostos(np_img, tpl, d.get("total"))
    d.update(imp)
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
    d["vencimento"] = to_date(text(r"Vencimento[:\s]*([0-9]{1,2}[\/\.\-][0-9]{1,2}[\/\.\-][0-9]{2,4})"))
    ident = text(r"(?:Identifica\w*|C[ÓO]DIGO\s+DO\s+CLIENTE)[^\d]*(\d{3}\.\d{3}-\d)")
    d["identificacao"] = ident
    cons = text(r"(?:Total\s*kWh\s*faturado|Consumo\s+medido.*?kWh|CONSUMO\s+ATIVO).*?(\d{4,6})")
    d["consumo_kwh"] = to_int(cons)
    d["icms_valor"] = money(r"(?:Valor total de ICMS|ICMS inclu[ií]do no valor da tarifa).*?(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["pis_valor"] = money(r"Valor\s+PIS(?:/PASEP)?\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})")
    d["cofins_valor"] = money(r"Valor\s+COFINS\s*[:\-]?\s*(\d{1,3}(?:\.\d{3})*,\d{2})")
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

# ======= Exports (BR formatting) =======
def write_csv(path, record: dict):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","template","processado_em"]
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=';')
        if not exists: w.writeheader()
        row = record.copy()
        row["consumo_kwh"] = br_int(row.get("consumo_kwh"))
        for k in ["total","icms_valor","pis_valor","cofins_valor","cip_valor"]:
            row[k] = br_money(row.get(k))
        w.writerow({c: row.get(c, "") for c in cols})

def write_txt(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Identificação: {record.get('identificacao','')}\n")
        f.write(f"Vencimento: {record.get('vencimento','')}\n")
        f.write(f"Mês faturado: {record.get('mes_faturado','')}\n")
        f.write(f"Consumo (kWh): {br_int(record.get('consumo_kwh'))}\n")
        f.write(f"Total (R$): {br_money(record.get('total'))}\n")
        f.write(f"ICMS (R$): {br_money(record.get('icms_valor'))}\n")
        f.write(f"PIS (R$): {br_money(record.get('pis_valor'))}\n")
        f.write(f"COFINS (R$): {br_money(record.get('cofins_valor'))}\n")
        f.write(f"CIP (R$): {br_money(record.get('cip_valor'))}\n")
        f.write(f"Arquivo: {record.get('arquivo_origem','')}\n")
        f.write(f"Template: {record.get('template','')}\n")
        f.write(f"Processado em: {record.get('processado_em','')}\n")

def write_json(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, record: dict):
    c = canvas.Canvas(path, pagesize=A4)
    w,h = A4; y = h-50
    c.setFont("Helvetica-Bold",14); c.drawString(40,y,"Resumo da Fatura de Energia")
    y -= 30; c.setFont("Helvetica",11)
    lines = [
        ("Identificação", record.get("identificacao")),
        ("Vencimento", record.get("vencimento")),
        ("Mês faturado", record.get("mes_faturado")),
        ("Consumo (kWh)", br_int(record.get("consumo_kwh"))),
        ("Total (R$)", br_money(record.get("total"))),
        ("ICMS (R$)", br_money(record.get("icms_valor"))),
        ("PIS (R$)", br_money(record.get("pis_valor"))),
        ("COFINS (R$)", br_money(record.get("cofins_valor"))),
        ("CIP (R$)", br_money(record.get("cip_valor"))),
        ("Arquivo", record.get("arquivo_origem")),
        ("Template", record.get("template")),
        ("Processado em", record.get("processado_em")),
    ]
    for k,v in lines:
        c.drawString(40,y,f"{k}: {v}"); y -= 18
        if y < 60: c.showPage(); y = h-50; c.setFont("Helvetica",11)
    c.save()

# ======= UI =======
st.set_page_config(page_title="Bot Faturas (EasyOCR)", layout="wide")
st.title("⚡ Bot de Faturas — EasyOCR + LLM (OpenRouter)")
file = st.file_uploader("Fatura (PNG/JPG/PDF)", type=["png","jpg","jpeg","pdf"])
export_opts = st.multiselect("Exportar como", ["CSV","TXT","PDF","JSON"], default=["CSV","JSON","PDF"])
go = st.button("Processar")

if go and file:
    progress = st.progress(0)
    status = st.empty()
    try:
        status.text("🔍 Lendo arquivo...")
        pil = load_first_page_as_rgb(file)
        np_img = pil_to_rgb(pil)
        progress.progress(20)

        status.text("🧠 Rodando OCR...")
        full_ocr = easy_text(np_img)
        progress.progress(45)

        status.text("🧭 Detectando template...")
        tpl = detect_template(np_img)
        tpl_name = tpl["name"] if tpl else "generic"
        progress.progress(60)

        status.text("📥 Extraindo campos...")
        pre = extract_zonal(np_img, tpl) if tpl else extract_generic(np_img)
        progress.progress(75)

        status.text("🤖 Limpando com LLM (se disponível)...")
        cleaned = call_llm_cleanup(full_ocr, pre)
        progress.progress(85)

        # merge + clamp final
        total_val = cleaned.get("total", pre.get("total"))
        rec = {
            "identificacao": cleaned.get("identificacao", pre.get("identificacao")),
            "vencimento": cleaned.get("vencimento", pre.get("vencimento")),
            "mes_faturado": cleaned.get("mes_faturado", pre.get("mes_faturado")),
            "consumo_kwh": cleaned.get("consumo_kwh", pre.get("consumo_kwh")),
            "total": clamp_money(total_val, total_val),
            "icms_valor": clamp_money(cleaned.get("icms_valor", pre.get("icms_valor")), total_val),
            "pis_valor": clamp_money(cleaned.get("pis_valor", pre.get("pis_valor")), total_val),
            "cofins_valor": clamp_money(cleaned.get("cofins_valor", pre.get("cofins_valor")), total_val),
            "cip_valor": clamp_money(cleaned.get("cip_valor", pre.get("cip_valor")), total_val),
            "arquivo_origem": file.name,
            "template": tpl_name,
            "processado_em": datetime.now().isoformat(timespec="seconds")
        }

        # UI de resultados
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Texto OCR")
            st.text_area("OCR bruto", full_ocr, height=320)
        with col2:
            st.subheader("Dados (JSON)")
            st.json(rec)

        # Exports
        status.text("💾 Salvando arquivos...")
        tmpdir = tempfile.mkdtemp(prefix="fatura_")
        base = os.path.splitext(file.name)[0]
        if "CSV" in export_opts:
            write_csv(os.path.join(tmpdir, "faturas.csv"), rec)
            st.download_button("Baixar CSV (; separador)", open(os.path.join(tmpdir,"faturas.csv"),"rb"), file_name="faturas.csv")
        if "TXT" in export_opts:
            p = os.path.join(tmpdir, f"{base}_fatura.txt"); write_txt(p, rec)
            st.download_button("Baixar TXT", open(p,"rb"), file_name=os.path.basename(p))
        if "JSON" in export_opts:
            p = os.path.join(tmpdir, f"{base}_fatura.json"); write_json(p, rec)
            st.download_button("Baixar JSON", open(p,"rb"), file_name=os.path.basename(p))
        if "PDF" in export_opts:
            p = os.path.join(tmpdir, f"{base}_fatura.pdf"); write_pdf(p, rec)
            st.download_button("Baixar PDF", open(p,"rb"), file_name=os.path.basename(p))

        progress.progress(100)
        status.text("✅ Concluído!")

    except Exception as e:
        progress.progress(0)
        status.text("")
        st.error(f"Falhou: {e}")
