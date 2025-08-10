# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 18:01:57 2025

@author: José Antônio
"""

import os, re, io, sys, argparse, sqlite3, hashlib, glob
from datetime import datetime
from decimal import Decimal
from dateutil.parser import parse as dtparse

import cv2
import numpy as np
import pytesseract
from PIL import Image
import pandas as pd
from sqlalchemy import create_engine

# ============== Utils =================

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def load_image_any(path):
    # PDF -> usa pdftoppm se tiver; senão tenta imagem
    if path.lower().endswith(".pdf"):
        try:
            import fitz  # PyMuPDF (opcional, se quiser converter PDF nativo)
        except Exception:
            raise SystemExit("Para PDF, instale PyMuPDF: pip install pymupdf")
        doc = fitz.open(path)
        pix = doc[0].get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGR)
    else:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Falha ao abrir {path}")
        return im

def preprocess(img):
    # deskew leve + binarização
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    return thr

def ocr(crop, psm=6):
    cfg = f'--oem 3 --psm {psm} -l por'
    return pytesseract.image_to_string(crop, config=cfg).strip()

def ocr_roi(gray, rel_roi, psm=6):
    h, w = gray.shape
    x,y,ww,hh = rel_roi
    x1,y1,x2,y2 = int(x*w), int(y*h), int((x+ww)*w), int((y+hh)*h)
    crop = gray[y1:y2, x1:x2]
    return ocr(crop, psm=psm)

def to_currency(s):
    if not s: return None
    s = re.sub(r"[^\d,\.]", "", s)
    if not s: return None
    s = s.replace(".", "").replace(",", ".")
    try: return float(s)
    except: return None

def to_int(s):
    m = re.search(r"(\d[\d\.]*)", s or "")
    if not m: return None
    return int(m.group(1).replace(".",""))

def to_date(s):
    try: return dtparse(s, dayfirst=True).date().isoformat()
    except: return None

def sha1_file(path, chunk=8192):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

# ============== Template Neoenergia (baseado na imagem enviada) ==============
NEOENERGIA_V2018 = {
    "name": "neoenergia_v2018",
    # coordenadas relativas (x,y,w,h) 0..1 — ajustadas pra esse layout
    "fields": {
        "identificacao": {"roi":[0.137,0.214,0.20,0.05], "regex": r"(\d[\d\.\-]+)"},
        "vencimento":    {"roi":[0.720,0.178,0.24,0.07], "post":"date"},
        "mes_faturado":  {"roi":[0.067,0.348,0.18,0.032]},
        "consumo_kwh":   {"roi":[0.515,0.452,0.44,0.055], "regex": r"(\d[\d\.]*)", "post":"int"},
        "total":         {"roi":[0.682,0.748,0.27,0.08], "post":"money"},
        # bloco de impostos embaixo à direita
        "icms_valor":    {"roi":[0.560,0.858,0.38,0.055], "regex": r"ICMS.*?([\d\.,]+)"},
        "pis_valor":     {"roi":[0.560,0.900,0.38,0.055], "regex": r"PIS.*?([\d\.,]+)"},
        "cofins_valor":  {"roi":[0.560,0.925,0.38,0.055], "regex": r"COFINS.*?([\d\.,]+)"},
    }
}

def postproc(value, kind):
    if kind == "money": return to_currency(value)
    if kind == "int":   return to_int(value)
    if kind == "date":  return to_date(value)
    return value

def extract_with_template(img_bgr, template):
    gray = preprocess(img_bgr)
    data, quality = {}, {}
    for k, meta in template["fields"].items():
        raw = ocr_roi(gray, meta["roi"], psm=6)
        quality[k] = len(raw)
        if "regex" in meta:
            m = re.search(meta["regex"], raw, re.I|re.S)
            raw = m.group(1) if m else raw
        if "post" in meta:
            raw = postproc(raw, meta["post"])
        data[k] = raw
    # heurística para CIP/PIS/COFINS quando aparecem juntos
    # tenta achar "Contribuição" na região central inferior (ajuste leve)
    try:
        cip_raw = ocr_roi(gray, [0.52,0.60,0.40,0.18], psm=6)
        m = re.search(r"CONTRIBUICAO.*?([\d\.,]+)", cip_raw, re.I|re.S)
        data["cip_valor"] = to_currency(m.group(1)) if m else None
    except Exception:
        data["cip_valor"] = None
    return data, quality

# ============== Fallback regex genérica (quando template falhar) ==============
def extract_generic(img_bgr):
    gray = preprocess(img_bgr)
    full = ocr(gray, psm=6)
    d = {}
    d["total"] = to_currency(re.search(r"Total\s+a\s+Pagar.*?([\d\.,]+)", full, re.I|re.S).group(1)) if re.search(r"Total\s+a\s+Pagar", full, re.I) else None
    d["consumo_kwh"] = to_int(re.search(r"Consumo.*?kWh.*?(\d[\d\.]*)", full, re.I|re.S).group(1)) if re.search(r"Consumo.*?kWh", full, re.I) else None
    d["vencimento"] = to_date(re.search(r"Vencimento[:\s]*([0-9\/\-\.]{8,10})", full, re.I).group(1)) if re.search(r"Vencimento", full, re.I) else None
    d["identificacao"] = re.search(r"Identifica\w*[\s:]*([\d\.\-]+)", full, re.I).group(1) if re.search(r"Identifica", full, re.I) else None
    m_icms = re.search(r"\bICMS\b.*?([\d\.,]+)", full, re.I|re.S)
    d["icms_valor"] = to_currency(m_icms.group(1)) if m_icms else None
    for k in ["pis_valor","cofins_valor"]:
        m = re.search(r"(PIS|COFINS).*?([\d\.,]+)", full, re.I|re.S)
        d[k] = to_currency(m.group(2)) if m else None
    m = re.search(r"Contribui\w+.*?([\d\.,]+)", full, re.I|re.S)
    d["cip_valor"] = to_currency(m.group(1)) if m else None
    return d, {"_mode":"generic"}

# ============== Persistência =================
def save_outputs(rows, outdir):
    ensure_dir(outdir)
    df = pd.DataFrame(rows)
    csv_path = os.path.join(outdir, "invoices.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    # SQLite
    engine = create_engine(f"sqlite:///{os.path.join(outdir,'invoices.sqlite')}")
    df.to_sql("invoices", engine, if_exists="replace", index=False)
    return csv_path, os.path.join(outdir,'invoices.sqlite')

# ============== CLI =================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Pasta com faturas (PDF/PNG/JPG)")
    ap.add_argument("--outdir", default="./out")
    ap.add_argument("--tesseract", default="", help="Caminho do executável do Tesseract (Windows)")
    args = ap.parse_args()

    if args.tesseract:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract

    files = []
    for ext in ("*.png","*.jpg","*.jpeg","*.pdf"):
        files.extend(glob.glob(os.path.join(args.input, ext)))
    if not files:
        print("Nenhum arquivo encontrado.")
        sys.exit(1)

    rows = []
    for f in files:
        try:
            img = load_image_any(f)
            data, q = extract_with_template(img, NEOENERGIA_V2018)
            # se total e consumo vierem vazios, tenta fallback
            if not data.get("total") and not data.get("consumo_kwh"):
                g, _ = extract_generic(img)
                for k,v in g.items():
                    data.setdefault(k, v)
            data["file"] = os.path.basename(f)
            data["file_sha1"] = sha1_file(f)
            data["provider"] = "Neoenergia"
            data["template"] = NEOENERGIA_V2018["name"]
            rows.append(data)
            print(f"OK: {os.path.basename(f)} -> total={data.get('total')} consumo={data.get('consumo_kwh')}")
        except Exception as e:
            print(f"ERRO {os.path.basename(f)}: {e}")

    csv_path, sqlite_path = save_outputs(rows, args.outdir)
    print(f"\nGerado:\n- {csv_path}\n- {sqlite_path}")

if __name__ == "__main__":
    main()
