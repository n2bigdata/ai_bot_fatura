

# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 02:15:00 2025

@author: José Antônio
"""

# bot_faturas.py
# -----------------------------------------------------------
# Bot de Faturas — EasyOCR + LLM (OpenRouter) + Streamlit
# Versão Retreinada com templates de alta precisão.
# -----------------------------------------------------------

import os, io, re, json, csv, tempfile, math, time
from datetime import datetime
from dateutil.parser import parse as dtparse

# Workarounds p/ Windows + OpenMP
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import streamlit as st
import numpy as np
import requests
import cv2
from PIL import Image
import fitz  # PyMuPDF
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
import easyocr

# ================== CONFIG ==================
API_KEY = os.getenv('OPENROUTER_API_KEY', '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')
MODEL = 'openai/gpt-oss-20b:free'

# ================== STREAMLIT UI ==================
st.set_page_config(page_title="Bot de Faturas (EasyOCR)", page_icon="⚡", layout="wide")
st.title("⚡ Bot de Faturas — EasyOCR + LLM (OpenRouter)")

# ================== UTIL: formatação BR ==================
def format_br_money(v):
    if v is None or (isinstance(v, str) and not v) or (isinstance(v, float) and math.isnan(v)):
        return ""
    try:
        v_float = float(v)
        s = f'{v_float:,.2f}'
        return s.replace(',', 'X').replace('.', ',').replace('X', '.')
    except (ValueError, TypeError):
        return str(v)

def format_br_int(n):
    if n is None or (isinstance(n, str) and not n):
        return ""
    try:
        n_int = int(n)
        s = f'{n_int:,}'
        return s.replace(',', '.')
    except (ValueError, TypeError):
        return str(n)

# ================== OCR: Reader cacheado ==================
@st.cache_resource(show_spinner=False, ttl=3600)
def get_reader():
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
    if ext in ['.png', '.jpg', '.jpeg', '.webp']:
        return Image.open(path).convert("RGB")
    if ext == '.pdf':
        return pdf_first_page_to_pil(path, dpi=220)
    raise RuntimeError(f"Formato não suportado: {ext} (Use PNG/JPG/PDF).")

def pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"))

def crop_rel(np_img: np.ndarray, roi_rel):
    h, w = np_img.shape[:2]
    x, y, ww, hh = roi_rel
    x1, y1 = max(0, int(x * w)), max(0, int(y * h))
    x2, y2 = min(w, int((x + ww) * w)), min(h, int((y + hh) * h))
    return np_img[y1:y2, x1:x2]

# ================== EasyOCR wrappers ==================
def easy_text(np_img: np.ndarray, paragraph=True) -> str:
    reader = get_reader()
    lines = reader.readtext(np_img, detail=0, paragraph=paragraph)
    if isinstance(lines, list):
        return "\n".join(lines).strip()
    return str(lines)

def easy_text_roi(np_img: np.ndarray, roi_rel) -> str:
    crop = crop_rel(np_img, roi_rel)
    return easy_text(crop)

# ================== Pós-processamento Robusto ==================
def to_money(s: str):
    if not s: return None
    s = str(s)
    s = re.sub(r'(?i)R\$|\s+', '', s)
    if not s: return None
    # Converte '1.234,56' para '1234.56'
    if ',' in s and '.' in s:
        s = s.replace('.', '').replace(',', '.')
    # Converte '1234,56' para '1234.56'
    elif ',' in s:
        s = s.replace(',', '.')
    
    try:
        # Pega o último número flutuante válido, mais robusto contra ruído
        matches = re.findall(r'(\d+\.\d{2})', s)
        return float(matches[-1]) if matches else float(s)
    except (ValueError, IndexError):
        return None

def to_int(s: str):
    if not s: return None
    s = str(s)
    # Encontra todos os números, limpa e pega o maior (geralmente o valor correto)
    numbers = re.findall(r'[\d\.]+', s)
    if not numbers: return None
    try:
        cleaned_numbers = [int(n.replace('.','').replace(',','')) for n in numbers]
        return max(cleaned_numbers)
    except (ValueError, TypeError):
        return None

def to_date(s: str):
    if not s: return None
    s = str(s)
    try:
        match = re.search(r'(\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4})', s)
        if match:
            return dtparse(match.group(1), dayfirst=True).date().isoformat()
    except (ValueError, TypeError):
        pass
    return None

# ================== Templates "Retreinados" ==================
TEMPLATE_2025_NF3E = {
    'name': 'neoenergia_2025_nf3e_verde',
    'anchors': {'header': [0.0, 0.0, 1.0, 0.15], 'pattern': r'(?i)DANFE|NF3e|NOTA\s+FISCAL\s+DE\s+ENERGIA\s+ELÉTRICA\s+ELETRONICA'},
    'fields': {
        'identificacao': {'roi': [0.40, 0.16, 0.22, 0.05], 'regex': r'([\d\.\-]+)', 'post': 'text'},
        'mes_faturado':  {'roi': [0.03, 0.21, 0.15, 0.06], 'post': 'text'},
        'vencimento':    {'roi': [0.74, 0.21, 0.22, 0.06], 'post': 'date'},
        'total':         {'roi': [0.25, 0.21, 0.18, 0.06], 'post': 'money'},
        'consumo_kwh':   {'roi': [0.05, 0.35, 0.55, 0.25], 'regex': r'(?i)CONSUMO\s+(?:FORA\s+)?PONTA.*?KWh\s*(\d[\d\.]*)', 'post': 'int', 'special': 'sum'},
        'icms_valor':    {'roi': [0.55, 0.35, 0.40, 0.25], 'regex': r'ICMS.*?([\d\.,]+)', 'post': 'money'},
        'pis_valor':     {'roi': [0.50, 0.80, 0.45, 0.15], 'regex': r'PIS\s+[\d\.,\s]+([\d\.,]+)', 'post': 'money'},
        'cofins_valor':  {'roi': [0.50, 0.80, 0.45, 0.15], 'regex': r'COFINS\s+[\d\.,\s]+([\d\.,]+)', 'post': 'money'},
        'cip_valor':     {'roi': [0.05, 0.35, 0.85, 0.45], 'regex': r'CONTRIB.*?P.BLICA.*?([\d\.,]+)', 'post': 'money'},
    }
}

TEMPLATE_2021 = {
    'name': 'neoenergia_2021_azul',
    'anchors': {'header': [0.0, 0.0, 1.0, 0.30], 'pattern': r'(?i)(Informe\s+este\s+n[uú]mero|NOTA\s+FISCAL/FATURA\s+DE\s+ENERGIA\s+ELÉTRICA)'},
    'fields': {
        'identificacao': {'roi': [0.38, 0.24, 0.28, 0.06], 'regex': r'([\d\.\-]+)', 'post': 'text'},
        'mes_faturado':  {'roi': [0.06, 0.18, 0.16, 0.06], 'post': 'text'},
        'vencimento':    {'roi': [0.72, 0.23, 0.25, 0.08], 'post': 'date'},
        'total':         {'roi': [0.70, 0.73, 0.26, 0.09], 'post': 'money'},
        'consumo_kwh':   {'roi': [0.05, 0.5, 0.80, 0.3], 'regex': r'CONSUMO\s+(?:F\s+)?PONTA\s*(\d[\d\.]+)', 'post': 'int', 'special': 'sum'},
        'icms_valor':    {'roi': [0.40, 0.85, 0.55, 0.08], 'regex': r'ICMS\s+Incluído\s+([\d\.,]+)', 'post': 'money'},
        'pis_valor':     {'roi': [0.40, 0.89, 0.55, 0.08], 'regex': r'PISPASEP\s+([\d\.,]+)', 'post': 'money'},
        'cofins_valor':  {'roi': [0.40, 0.89, 0.55, 0.10], 'regex': r'COFINS\s+([\d\.,]+)', 'post': 'money'},
        'cip_valor':     {'roi': [0.50, 0.60, 0.48, 0.20], 'regex': r'CONTRIBUICAO\s+DE\s+I\.\s*PUBLICA.*?([\d\.,]+)', 'post': 'money'},
    }
}

TEMPLATE_2018 = {
    'name': 'neoenergia_2018_segunda_via',
    'anchors': {'header': [0.0, 0.15, 1.0, 0.15], 'pattern': r'(?i)SEGUNDA\s+VIA'},
    'fields': {
        'identificacao': {'roi': [0.13, 0.22, 0.22, 0.06], 'regex': r'(\d[\d\.\-]+)', 'post': 'text'},
        'mes_faturado':  {'roi': [0.06, 0.28, 0.16, 0.06], 'post': 'text'},
        'vencimento':    {'roi': [0.72, 0.18, 0.24, 0.07], 'post': 'date'},
        'total':         {'roi': [0.68, 0.75, 0.28, 0.08], 'post': 'money'},
        'consumo_kwh':   {'roi': [0.52, 0.45, 0.42, 0.06], 'regex': r'(\d[\d\.]+)', 'post': 'int'},
        'icms_valor':    {'roi': [0.50, 0.82, 0.48, 0.08], 'regex': r'Valor\s+do\s+ICMS\s+([\d\.,]+)', 'post': 'money'},
        'pis_valor':     {'roi': [0.50, 0.89, 0.48, 0.05], 'regex': r'PIS/PASEP\s+([\d\.,]+)', 'post': 'money'},
        'cofins_valor':  {'roi': [0.50, 0.92, 0.48, 0.05], 'regex': r'COFINS\s+([\d\.,]+)', 'post': 'money'},
        'cip_valor':     {'roi': [0.50, 0.55, 0.48, 0.20], 'regex': r'CONTRIBUICAO\s+DE\s+I\.\s+PUBLICA\s+([\d\.,]+)', 'post': 'money'},
    }
}

TEMPLATE_2013 = {
    'name': 'neoenergia_2013_antiga',
    'anchors': {'header': [0.0, 0.20, 1.0, 0.15], 'pattern': r'(?i)Total\s+kWh\s+faturado'},
    'fields': {
        'identificacao': {'roi': [0.74, 0.19, 0.22, 0.06], 'regex': r'(\d[\d\.\-]+)', 'post': 'text'},
        'mes_faturado':  {'roi': [0.05, 0.22, 0.15, 0.06], 'post': 'text'},
        'vencimento':    {'roi': [0.38, 0.22, 0.22, 0.06], 'post': 'date'},
        'total':         {'roi': [0.72, 0.74, 0.23, 0.08], 'post': 'money'},
        'consumo_kwh':   {'roi': [0.60, 0.22, 0.20, 0.06], 'regex': r'(\d[\d\.]+)', 'post': 'int'},
        'icms_valor':    {'roi': [0.55, 0.80, 0.43, 0.15], 'regex': r'ICMS.*?([\d\.,]+)', 'post': 'money', 'special': 'sum'},
        'pis_valor':     {'roi': [0.58, 0.90, 0.36, 0.06], 'regex': r'PIS.*?([\d\.,]+)', 'post': 'money'},
        'cofins_valor':  {'roi': [0.58, 0.94, 0.36, 0.06], 'regex': r'COFINS.*?([\d\.,]+)', 'post': 'money'},
        'cip_valor':     {'roi': [0.50, 0.58, 0.45, 0.22], 'regex': r'PUBLICA.*?([\d\.,]+)', 'post': 'money'},
    }
}

TEMPLATES = [TEMPLATE_2025_NF3E, TEMPLATE_2021, TEMPLATE_2018, TEMPLATE_2013]

# ================== Template engine ==================
def detect_template(np_img: np.ndarray):
    for tpl in TEMPLATES:
        header_roi = tpl['anchors']['header']
        pattern = tpl['anchors']['pattern']
        text = easy_text_roi(np_img, header_roi)
        if re.search(pattern, text, re.I | re.S):
            st.success(f"✅ Template detectado: **{tpl['name']}**")
            return tpl
    st.warning("⚠️ Nenhum template específico detectado. Usando extração genérica.")
    return None

def postproc(val, kind):
    if kind == 'money': return to_money(val)
    if kind == 'int': return to_int(val)
    if kind == 'date': return to_date(val)
    return val

def extract_zonal(np_img: np.ndarray, tpl: dict) -> dict:
    data = {}
    for key, meta in tpl['fields'].items():
        raw_text = easy_text_roi(np_img, meta['roi'])
        found_val = None
        
        # Lógica especial para somar valores
        if meta.get('special') == 'sum':
            matches = re.findall(meta['regex'], raw_text, re.I | re.S)
            if matches:
                numbers = [postproc(m, meta['post']) for m in matches]
                found_val = sum(n for n in numbers if n is not None)
        # Extração normal com regex
        elif 'regex' in meta:
            match = re.search(meta['regex'], raw_text, re.I | re.S)
            found_val = match.group(1).strip() if match else raw_text.strip()
        # Extração simples sem regex
        else:
            found_val = raw_text.strip()

        # Aplica pós-processamento se não for uma soma (já processada)
        if meta.get('special') != 'sum':
            data[key] = postproc(found_val, meta.get('post', 'text'))
        else:
            data[key] = found_val # Valor já somado e processado

    # Lógica para CIP/COSIP que pode estar fora dos campos principais
    if tpl.get('extras'):
      area = tpl['extras'].get("cip_search_area")
      rgx = tpl['extras'].get("cip_regex")
      if area and rgx:
          chunk = easy_text_roi(np_img, area)
          m = re.search(rgx, chunk, re.I|re.S)
          if m:
              data["cip_valor"] = to_money(m.group(1))

    return data

def extract_generic(full_text: str) -> dict:
    d = {}
    d['total'] = to_money(re.search(r'TOTAL\s+A\s+PAGAR\s*R?\$\s*([\d\.,]+)', full_text, re.I | re.S).group(1) if re.search(r'TOTAL\s+A\s+PAGAR\s*R?\$\s*([\d\.,]+)', full_text, re.I | re.S) else None)
    d['vencimento'] = to_date(re.search(r'Vencimento[:\s]*(\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4})', full_text, re.I).group(1) if re.search(r'Vencimento[:\s]*(\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4})', full_text, re.I) else None)
    d['identificacao'] = re.search(r'(?:Identifica\w*|C[ÓO]DIGO\s+DO\s+CLIENTE)[^\d\n]*([\d\.\-]+)', full_text, re.I).group(1).strip() if re.search(r'(?:Identifica\w*|C[ÓO]DIGO\s+DO\s+CLIENTE)[^\d\n]*([\d\.\-]+)', full_text, re.I) else None
    d['consumo_kwh'] = to_int(re.search(r'(?:Total\s*kWh\s*faturado|Consumo\s+medido.*?kWh|CONSUMO\s+ATIVO)[\s\w]*?(\d[\d\.]+)', full_text, re.I).group(1) if re.search(r'(?:Total\s*kWh\s*faturado|Consumo\s+medido.*?kWh|CONSUMO\s+ATIVO)[\s\w]*?(\d[\d\.]+)', full_text, re.I) else None)
    return d

# ================== LLM, Exports, e Pipeline ==================
# O restante do código (LLM, exports, UI) não precisa de alterações.
def call_llm_cleanup(raw_text: str, pre_fields: dict):
    # Converte valores para string para o prompt JSON, tratando Nones.
    fields_for_prompt = {k: str(v) for k, v in pre_fields.items() if v is not None}

    system_prompt = """
    Você é um assistente especialista em normalizar dados de faturas de energia brasileiras da Neoenergia.
    Sua tarefa é analisar o texto extraído por OCR e os campos já identificados para preencher ou corrigir um JSON.
    Responda APENAS com o objeto JSON final. Não inclua explicações ou texto adicional.
    Se um valor não puder ser determinado com certeza, use `null`.
    - `vencimento` deve estar no formato AAAA-MM-DD.
    - `mes_faturado` é o mês de referência da fatura (ex: JAN/2025).
    - Valores monetários e consumo devem ser números (`float` ou `int`), não strings.
    """
    
    user_prompt = f"""
    **Texto OCR da Fatura (pode conter ruído):**
    ```
    {raw_text[:4000]}
    ```

    **Campos pré-extraídos (use como base, corrija se necessário):**
    ```json
    {json.dumps(fields_for_prompt, indent=2, ensure_ascii=False)}
    ```

    **Responda apenas com o JSON completo contendo os seguintes campos:**
    `identificacao` (string), `vencimento` (string AAAA-MM-DD), `mes_faturado` (string), `consumo_kwh` (int), `total` (float), `icms_valor` (float), `pis_valor` (float), `cofins_valor` (float), `cip_valor` (float).
    """

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"}
    }
    
    try:
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        content = response.json()['choices'][0]['message']['content']
        # Tenta carregar o JSON da resposta
        return json.loads(content)
    except (requests.RequestException, json.JSONDecodeError, KeyError) as e:
        st.toast(f"LLM indisponível ou resposta inválida: {e}")
        out = pre_fields.copy()
        out['_llm_warning'] = "LLM indisponível; usando só OCR."
        return out

def write_csv(path, record: dict):
    cols = ['identificacao', 'vencimento', 'mes_faturado', 'consumo_kwh', 'total',
            'icms_valor', 'pis_valor', 'cofins_valor', 'cip_valor',
            'arquivo_origem', 'template', 'processado_em']
    file_exists = os.path.isfile(path)
    with open(path, 'a', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        if not file_exists:
            writer.writeheader()
        writer.writerow({c: record.get(c, '') for c in cols})

def write_txt(path, rec):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"Identificação: {rec.get('identificacao','')}\n")
        f.write(f"Vencimento: {rec.get('vencimento','')}\n")
        f.write(f"Mês faturado: {rec.get('mes_faturado','')}\n")
        f.write(f"Consumo (kWh): {format_br_int(rec.get('consumo_kwh'))}\n")
        f.write(f"Total (R$): {format_br_money(rec.get('total'))}\n")
        f.write(f"ICMS (R$): {format_br_money(rec.get('icms_valor'))}\n")
        f.write(f"PIS (R$): {format_br_money(rec.get('pis_valor'))}\n")
        f.write(f"COFINS (R$): {format_br_money(rec.get('cofins_valor'))}\n")
        f.write(f"CIP (R$): {format_br_money(rec.get('cip_valor'))}\n")
        f.write("-------------------------------------\n")
        f.write(f"Arquivo: {rec.get('arquivo_origem','')}\n")
        f.write(f"Template: {rec.get('template','')}\n")
        f.write(f"Processado em: {rec.get('processado_em','')}\n")

def write_json(path, record: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=4)

def write_pdf(path, rec):
    c = canvas.Canvas(path, pagesize=A4)
    w, h = A4
    y = h - 2 * cm
    c.setFont("Helvetica-Bold", 16)
    c.drawString(2 * cm, y, "Resumo da Fatura de Energia")
    y -= 1.5 * cm
    c.setFont("Helvetica", 11)
    items = [
        ("Identificação", rec.get('identificacao', 'N/A')),
        ("Vencimento", rec.get('vencimento', 'N/A')),
        ("Mês Faturado", rec.get('mes_faturado', 'N/A')),
        ("Consumo (kWh)", format_br_int(rec.get('consumo_kwh')) or 'N/A'),
        ("Total a Pagar (R$)", format_br_money(rec.get('total')) or 'N/A'),
        ("ICMS (R$)", format_br_money(rec.get('icms_valor')) or 'N/A'),
        ("PIS (R$)", format_br_money(rec.get('pis_valor')) or 'N/A'),
        ("COFINS (R$)", format_br_money(rec.get('cofins_valor')) or 'N/A'),
        ("CIP/COSIP (R$)", format_br_money(rec.get('cip_valor')) or 'N/A'),
    ]
    for label, value in items:
        c.setFont("Helvetica-Bold", 11)
        c.drawString(2 * cm, y, f"{label}:")
        c.setFont("Helvetica", 11)
        c.drawString(7 * cm, y, str(value))
        y -= 0.8 * cm
    y -= 1 * cm
    c.setStrokeColorRGB(0.8, 0.8, 0.8)
    c.line(2 * cm, y, w - 2 * cm, y)
    y -= 0.8 * cm
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(2*cm, y, f"Arquivo de Origem: {rec.get('arquivo_origem', 'N/A')}")
    y -= 0.5 * cm
    c.drawString(2*cm, y, f"Template Utilizado: {rec.get('template', 'N/A')}")
    y -= 0.5 * cm
    c.drawString(2*cm, y, f"Processado em: {rec.get('processado_em', 'N/A')}")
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

#@st.cache_data(show_spinner=False)
def process_file_logic(_uploaded_file_bytes, filename, use_llm):
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(filename)[1]) as tmp:
        tmp.write(_uploaded_file_bytes)
        tmp_path = tmp.name

    try:
        img_pil = load_first_page_as_rgb(tmp_path)
        np_img = pil_to_rgb(img_pil)
        tpl = detect_template(np_img)
        
        if tpl:
            template_name = tpl['name']
            pre_fields = extract_zonal(np_img, tpl)
        else:
            template_name = 'generic'
            full_text_for_generic = easy_text(np_img)
            pre_fields = extract_generic(full_text_for_generic)

        if use_llm:
            full_text_for_llm = easy_text(np_img)
            cleaned_data = call_llm_cleanup(full_text_for_llm, pre_fields)
        else:
            cleaned_data = pre_fields
        
        agora = datetime.now().isoformat(timespec='seconds')
        rec = {
            'identificacao': cleaned_data.get('identificacao'),
            'vencimento': cleaned_data.get('vencimento'),
            'mes_faturado': cleaned_data.get('mes_faturado'),
            'consumo_kwh': cleaned_data.get('consumo_kwh'),
            'total': cleaned_data.get('total'),
            'icms_valor': cleaned_data.get('icms_valor'),
            'pis_valor': cleaned_data.get('pis_valor'),
            'cofins_valor': cleaned_data.get('cofins_valor'),
            'cip_valor': cleaned_data.get('cip_valor'),
            'arquivo_origem': filename,
            'template': template_name,
            'processado_em': agora
        }
        return rec, np_img, full_text_for_llm if use_llm else ""
    
    finally:
        os.unlink(tmp_path)

def run_processing(uploaded_file, export_formats, use_llm):
    if not uploaded_file:
        st.warning("Por favor, envie uma fatura (PDF/JPG/PNG).")
        return

    try:
        with st.spinner("Processando fatura... Isso pode levar um minuto."):
            file_bytes = uploaded_file.getvalue()
            result_record, np_img, full_text = process_file_logic(file_bytes, uploaded_file.name, use_llm)

        st.success("Fatura processada com sucesso!")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 Dados Estruturados")
            display_data = {
                "Identificação": result_record.get('identificacao'),
                "Vencimento": result_record.get('vencimento'),
                "Mês Faturado": result_record.get('mes_faturado'),
                "Consumo (kWh)": format_br_int(result_record.get('consumo_kwh')),
                "Total (R$)": format_br_money(result_record.get('total')),
                "ICMS (R$)": format_br_money(result_record.get('icms_valor')),
                "PIS (R$)": format_br_money(result_record.get('pis_valor')),
                "COFINS (R$)": format_br_money(result_record.get('cofins_valor')),
                "CIP/COSIP (R$)": format_br_money(result_record.get('cip_valor')),
                "Template": result_record.get('template')
            }
            st.json(display_data)

            if export_formats:
                st.subheader("⬇️ Download dos Arquivos")
                base_name = os.path.splitext(uploaded_file.name)[0]
                with tempfile.TemporaryDirectory() as tmpdir:
                    export_paths = {}
                    if "CSV" in export_formats:
                        path = os.path.join(tmpdir, "faturas_exportadas.csv")
                        write_csv(path, result_record)
                        export_paths["CSV"] = path
                    if "TXT" in export_formats:
                        path = os.path.join(tmpdir, f"{base_name}_resumo.txt")
                        write_txt(path, result_record)
                        export_paths["TXT"] = path
                    if "JSON" in export_formats:
                        path = os.path.join(tmpdir, f"{base_name}_dados.json")
                        write_json(path, result_record)
                        export_paths["JSON"] = path
                    if "PDF" in export_formats:
                        path = os.path.join(tmpdir, f"{base_name}_resumo.pdf")
                        write_pdf(path, result_record)
                        export_paths["PDF"] = path

                    btn_cols = st.columns(len(export_formats))
                    for i, fmt in enumerate(export_formats):
                        with btn_cols[i]:
                            with open(export_paths[fmt], "rb") as file_bytes_dl:
                                st.download_button(
                                    label=f"Baixar {fmt}",
                                    data=file_bytes_dl,
                                    file_name=os.path.basename(export_paths[fmt]),
                                    mime="application/octet-stream",
                                    use_container_width=True
                                )
        with col2:
            st.subheader("🖼️ Imagem da Fatura")
            st.image(np_img, use_column_width=True)
            if use_llm and full_text:
                with st.expander("Ver texto OCR completo"):
                    st.text_area("Texto enviado ao LLM", full_text, height=200)

    except Exception as e:
        st.error(f"Ocorreu um erro durante o processamento: {e}")
        st.exception(e)

# ================== UI (entrada/ação) ==================
st.sidebar.header("Configurações")
uploaded_file = st.sidebar.file_uploader("1. Envie a Fatura", type=['png', 'jpg', 'jpeg', 'pdf'])
export_opts = st.sidebar.multiselect("2. Formatos para Exportar", ["CSV", "TXT", "PDF", "JSON"], default=["PDF", "JSON"])
use_llm_cleanup = st.sidebar.toggle("3. Usar LLM para limpar dados?", value=True, help="Usa a API da OpenRouter para corrigir e completar os dados extraídos pelo OCR. Requer uma chave de API válida.")

if st.sidebar.button("Processar Fatura", type="primary", use_container_width=True):
    run_processing(uploaded_file, export_opts, use_llm_cleanup) # <--- Argumentos na ordem correta