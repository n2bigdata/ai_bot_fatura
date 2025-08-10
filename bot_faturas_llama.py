
# -*- coding: utf-8 -*-
"""
Bot de Faturas — LLM Vision direto (OpenRouter Llama 3.2 Vision)
- Upload de PDF/JPG/PNG
- Converte 1ª página (se PDF) para imagem
- Envia imagem pro modelo multimodal (sem OCR clássico)
- Extrai JSON padronizado e exporta CSV/TXT/PDF/JSON
- Formatação BR (ponto milhar, vírgula decimal)
Autor: você + Jão 😅
"""

import os, io, re, csv, json, math, base64, tempfile
from datetime import datetime
from dateutil.parser import parse as dtparse

import streamlit as st
import requests
from PIL import Image
import fitz  # PyMuPDF
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# ============ CONFIG ============
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
MODEL = "meta-llama/llama-3.2-11b-vision-instruct:free"  # multimodal e grátis no OpenRouter

st.set_page_config(page_title="Bot de Faturas (LLM Vision)", page_icon="⚡", layout="wide")
st.title("⚡ Bot de Faturas — Llama 3.2 Vision (OpenRouter)")

# ============ Helpers básicos ============
def format_br_money(v):
    if v is None or (isinstance(v, float) and math.isnan(v)): return ""
    try:
        v = float(v)
    except Exception:
        return str(v)
    s = f"{v:,.2f}"  # 1,234,567.89
    return s.replace(",", "X").replace(".", ",").replace("X", ".")

def format_br_int(n):
    if n is None: return ""
    try:
        n = int(n)
    except Exception:
        return str(n)
    s = f"{n:,}"  # 1,234,567
    return s.replace(",", ".")

def pdf_first_page_to_png_bytes(path, dpi=220) -> bytes:
    doc = fitz.open(path)
    try:
        page = doc.load_page(0)
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()

def load_first_page_bytes(filename: str, file_bytes: bytes) -> bytes:
    ext = os.path.splitext(filename)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        # normaliza em PNG
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue()
    elif ext == ".pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            return pdf_first_page_to_png_bytes(tmp_path, dpi=220)
        finally:
            try: os.unlink(tmp_path)
            except: pass
    else:
        raise RuntimeError("Formato não suportado (use PDF/PNG/JPG).")

def data_uri_png(b: bytes) -> str:
    b64 = base64.b64encode(b).decode("utf-8")
    return f"data:image/png;base64,{b64}"

# ============ Chamada OpenRouter (Vision) ============
SYSTEM_PROMPT = (
    "Você extrai dados estruturados de faturas de energia brasileiras (Neoenergia). "
    "Receba a imagem e devolva SOMENTE um JSON com os campos abaixo. "
    "Se não tiver certeza, use null. "
    "Campos: identificacao (string), vencimento (AAAA-MM-DD), mes_faturado (string), "
    "consumo_kwh (int), total (float), icms_valor (float), pis_valor (float), "
    "cofins_valor (float), cip_valor (float). "
    "Dicas: 'Total a Pagar' é o valor principal; 'Identificação' pode ser código do cliente; "
    "datas brasileiras são dia/mês/ano. Converta vencimento para AAAA-MM-DD."
)

USER_TEXT = (
    "Extraia cuidadosamente os campos solicitados da fatura na imagem e responda APENAS o JSON. "
    "Não retorne explicação. Se um campo não existir de forma inequívoca, use null."
)

def call_openrouter_vision(png_bytes: bytes, retries: int = 2) -> dict:
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Defina OPENROUTER_API_KEY (OpenRouter).")

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    img_uri = data_uri_png(png_bytes)
    payload = {
        "model": MODEL,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_TEXT},
                {"type": "image_url", "image_url": {"url": img_uri}}
            ]},
        ],
        "temperature": 0.0,
    }

    last_err = None
    for _ in range(retries + 1):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Falha na chamada OpenRouter: {last_err}")

# ============ Export ============
def write_csv(path, record: dict):
    cols = ["identificacao","vencimento","mes_faturado","consumo_kwh","total",
            "icms_valor","pis_valor","cofins_valor","cip_valor",
            "arquivo_origem","processado_em"]
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not exists: w.writeheader()
        w.writerow({c: record.get(c, "") for c in cols})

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
        f.write(f"Processado em: {rec.get('processado_em','')}\n")

def write_json_file(path, record: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

def write_pdf(path, rec):
    c = canvas.Canvas(path, pagesize=A4)
    w, h = A4
    y = h - 50
    c.setFont("Helvetica-Bold", 14); c.drawString(40, y, "Resumo da Fatura de Energia")
    y -= 28; c.setFont("Helvetica", 11)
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
        ("Processado em", rec.get("processado_em","")),
    ]
    for k,v in items:
        c.drawString(40, y, f"{k}: {v}"); y -= 17
        if y < 60:
            c.showPage(); y = h - 50; c.setFont("Helvetica", 11)
    c.save()

def export_all(rec, original_name, export_formats):
    tmpdir = tempfile.mkdtemp(prefix="fatura_")
    out_paths = []
    base = os.path.splitext(os.path.basename(original_name))[0]

    if "CSV" in export_formats:
        p = os.path.join(tmpdir, "faturas.csv"); write_csv(p, rec); out_paths.append(p)
    if "TXT" in export_formats:
        p = os.path.join(tmpdir, f"{base}_fatura.txt"); write_txt(p, rec); out_paths.append(p)
    if "JSON" in export_formats:
        p = os.path.join(tmpdir, f"{base}_fatura.json"); write_json_file(p, rec); out_paths.append(p)
    if "PDF" in export_formats:
        p = os.path.join(tmpdir, f"{base}_fatura.pdf"); write_pdf(p, rec); out_paths.append(p)
    return out_paths

# ============ UI ============
with st.sidebar:
    st.header("Configurações")
    file = st.file_uploader("1) Envie a fatura (PDF/PNG/JPG)", type=["pdf","png","jpg","jpeg","webp"])
    export_opts = st.multiselect("2) Exportar como", ["CSV","TXT","PDF","JSON"], default=["PDF","JSON"])
    show_image = st.toggle("Mostrar imagem processada", value=True)
    st.caption("Use a variável de ambiente OPENROUTER_API_KEY.")

if st.sidebar.button("Processar", type="primary", use_container_width=True):
    if not file:
        st.warning("Envie uma fatura primeiro.")
    else:
        status = st.status("Iniciando…", expanded=True)
        pbar = st.progress(0.0)
        step = 0
        def tick(msg):
            nonlocal step
            step += 1
            status.update(label=msg)
            pbar.progress(min(1.0, step/5))

        try:
            tick("1/5 Convertendo entrada para imagem…")
            img_bytes = load_first_page_bytes(file.name, file.getvalue())

            tick("2/5 Chamando Llama 3.2 Vision (OpenRouter)…")
            data = call_openrouter_vision(img_bytes)

            # saneamento básico do JSON
            def _get(k): return data.get(k) if isinstance(data, dict) else None
            rec = {
                "identificacao": _get("identificacao"),
                "vencimento": _get("vencimento"),
                "mes_faturado": _get("mes_faturado"),
                "consumo_kwh": _get("consumo_kwh"),
                "total": _get("total"),
                "icms_valor": _get("icms_valor"),
                "pis_valor": _get("pis_valor"),
                "cofins_valor": _get("cofins_valor"),
                "cip_valor": _get("cip_valor"),
                "arquivo_origem": file.name,
                "processado_em": datetime.now().isoformat(timespec="seconds"),
            }

            tick("3/5 Montando visualização…")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 Dados estruturados (pt-BR)")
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
                })
                with st.expander("JSON bruto retornado pelo modelo"):
                    st.json(data)
            with col2:
                if show_image:
                    st.subheader("🖼️ Imagem analisada")
                    st.image(Image.open(io.BytesIO(img_bytes)), use_column_width=True)

            tick("4/5 Gerando arquivos de exportação…")
            out_paths = export_all(rec, file.name, export_opts)

            tick("5/5 Concluído ✅")
            status.update(state="complete")
            st.success("Arquivos prontos:")
            for p in out_paths:
                with open(p, "rb") as fh:
                    st.download_button(
                        "Baixar " + os.path.basename(p),
                        data=fh.read(),
                        file_name=os.path.basename(p),
                        mime="application/octet-stream",
                        use_container_width=True
                    )
        except Exception as e:
            status.update(state="error")
            st.error(f"Falha ao processar: {e}")
            st.exception(e)
