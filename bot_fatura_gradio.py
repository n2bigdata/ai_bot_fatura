# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 18:14:41 2025

@author: José Antônio
"""

import os, io, re, json, tempfile, csv
from datetime import datetime
from dateutil.parser import parse as dtparse

import gradio as gr
import requests
import cv2
import pytesseract
import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# --------- Config ---------
MODEL = "openai/gpt-oss-20b:free"
API_KEY = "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"  # Sua chave aqui

pytesseract.pytesseract.tesseract_cmd = r"/usr/bin/tesseract"  # ajuste no Windows

# --------- OCR helpers ---------
def preprocess_image(image: Image.Image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return thr

def extract_text(image_bin):
    cfg = "--oem 3 --psm 6 -l por"
    return pytesseract.image_to_string(image_bin, config=cfg)

# --------- LLM via OpenRouter ---------
def call_llm(raw_text: str):
    system = "Você extrai e normaliza dados de faturas de energia brasileiras. Responda só JSON."
    prompt = f"""
Extraia e normalize os campos abaixo do texto OCR. Use null se não houver.

Campos (keys exatas):
identificacao, vencimento (AAAA-MM-DD), mes_faturado, consumo_kwh (int), total (float),
icms_valor (float), pis_valor (float), cofins_valor (float), cip_valor (float).

Texto OCR:
\"\"\"{raw_text}\"\"\"
Retorne APENAS um JSON.
""".strip()

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "bot-faturas"
    }
    data = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0
    }
    r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data, timeout=60)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    try:
        start = content.find("{")
        end   = content.rfind("}")
        return json.loads(content[start:end+1])
    except Exception:
        return {"erro":"Falha ao interpretar JSON da LLM", "resposta": content}

# --------- Export helpers ---------
def write_csv(path, record: dict):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor","arquivo_origem","processado_em"]
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists:
            w.writeheader()
        w.writerow({c: record.get(c) for c in cols})

def write_txt(path, record: dict):
    lines = [f"{k}: {record.get(k)}" for k in record.keys()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def write_json(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, record: dict):
    c = canvas.Canvas(path, pagesize=A4)
    w, h = A4
    y = h - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Resumo da Fatura de Energia")
    c.setFont("Helvetica", 11)
    y -= 30
    for k, v in record.items():
        c.drawString(40, y, f"{k}: {v}")
        y -= 18
        if y < 60:
            c.showPage(); y = h - 50; c.setFont("Helvetica", 11)
    c.save()

# --------- Pipeline único ---------
def process_invoice(file, export_formats):
    if file is None:
        return "Envie um arquivo.", "", None

    image = Image.open(file.name).convert("RGB")
    img_bin = preprocess_image(image)
    raw_text = extract_text(img_bin)

    llm_result = call_llm(raw_text)

    agora = datetime.now().isoformat(timespec="seconds")
    rec = {
        "identificacao": llm_result.get("identificacao"),
        "vencimento": llm_result.get("vencimento"),
        "mes_faturado": llm_result.get("mes_faturado"),
        "consumo_kwh": llm_result.get("consumo_kwh"),
        "total": llm_result.get("total"),
        "icms_valor": llm_result.get("icms_valor"),
        "pis_valor": llm_result.get("pis_valor"),
        "cofins_valor": llm_result.get("cofins_valor"),
        "cip_valor": llm_result.get("cip_valor"),
        "arquivo_origem": os.path.basename(file.name),
        "processado_em": agora
    }

    tempdir = tempfile.mkdtemp(prefix="fatura_")
    outputs = []

    base = os.path.splitext(os.path.basename(file.name))[0]
    if "CSV" in export_formats:
        csv_path = os.path.join(tempdir, "faturas.csv")
        write_csv(csv_path, rec)
        outputs.append(csv_path)
    if "TXT" in export_formats:
        txt_path = os.path.join(tempdir, f"{base}_fatura.txt")
        write_txt(txt_path, rec)
        outputs.append(txt_path)
    if "JSON" in export_formats:
        json_path = os.path.join(tempdir, f"{base}_fatura.json")
        write_json(json_path, rec)
        outputs.append(json_path)
    if "PDF" in export_formats:
        pdf_path = os.path.join(tempdir, f"{base}_fatura.pdf")
        write_pdf(pdf_path, rec)
        outputs.append(pdf_path)

    return raw_text, json.dumps(rec, ensure_ascii=False, indent=2), outputs

# --------- Gradio UI ---------
with gr.Blocks(title="Bot de Faturas") as demo:
    gr.Markdown("## ⚡ Bot Leitor de Faturas — OCR + LLM (OpenRouter)\nCarregue uma fatura (imagem). Escolha os formatos de exportação e processe.")

    file_in = gr.File(label="Fatura (PNG/JPG)", file_types=[".png",".jpg",".jpeg"])
    export = gr.CheckboxGroup(choices=["CSV","TXT","PDF","JSON"], value=["CSV","JSON","PDF"], label="Exportar como")
    btn = gr.Button("Processar")

    raw_box = gr.Textbox(label="Texto OCR (bruto)", lines=12)
    json_box = gr.Textbox(label="Dados estruturados (JSON)", lines=12)
    files_out = gr.Files(label="Arquivos gerados (baixe aqui)")

    btn.click(process_invoice, inputs=[file_in, export], outputs=[raw_box, json_box, files_out])

if __name__ == "__main__":
    demo.launch()
