# -*- coding: utf-8 -*-
"""
Created on Sat Aug  9 18:09:22 2025

@author: José Antônio
"""

import gradio as gr
import requests
import cv2
import pytesseract
import re
from PIL import Image
import numpy as np
import tempfile
import os
import json

# ========================
# CONFIGURAÇÕES
# ========================
OPENROUTER_API_KEY = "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"
MODEL = "openai/gpt-oss-20b:free"

pytesseract.pytesseract.tesseract_cmd = r"/usr/bin/tesseract"  # Ajuste no Windows

# ========================
# FUNÇÕES
# ========================

def preprocess_image(image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    return thr

def extract_text(image):
    config = "--oem 3 --psm 6 -l por"
    return pytesseract.image_to_string(image, config=config)

def call_llm(raw_text):
    prompt = f"""
Extraia e normalize as informações principais de uma fatura de energia elétrica do texto abaixo.
Retorne no formato JSON com:
identificacao, vencimento, mes_faturado, consumo_kwh, total, icms_valor, pis_valor, cofins_valor, cip_valor.

Texto OCR:
{raw_text}
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Você é um extrator de dados de faturas elétricas."},
            {"role": "user", "content": prompt}
        ]
    }
    response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
    if response.status_code == 200:
        content = response.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except:
            return {"erro": "Falha ao interpretar JSON", "resposta_bruta": content}
    else:
        return {"erro": "Falha na API", "detalhe": response.text}

def process_invoice(file):
    image = Image.open(file)
    processed = preprocess_image(image)
    raw_text = extract_text(processed)
    llm_result = call_llm(raw_text)
    return raw_text, json.dumps(llm_result, indent=2, ensure_ascii=False)

# ========================
# INTERFACE GRADIO
# ========================
with gr.Blocks() as demo:
    gr.Markdown("# ⚡ Bot Leitor de Faturas de Energia")
    gr.Markdown("Envie uma fatura (imagem ou PDF convertido) para extrair os dados principais.")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Upload da Fatura", file_types=[".png", ".jpg", ".jpeg"])
            btn = gr.Button("Processar")
        with gr.Column():
            raw_text_out = gr.Textbox(label="Texto OCR Bruto", lines=15)
            json_out = gr.Textbox(label="Dados Estruturados", lines=15)

    btn.click(fn=process_invoice, inputs=file_input, outputs=[raw_text_out, json_out])

demo.launch()
