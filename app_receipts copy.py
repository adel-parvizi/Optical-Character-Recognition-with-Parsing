"""
Streamlit App — Task 3: Receipt OCR with GPT-4o (Vision Model)
"""
import streamlit as st
import json
import base64
from io import BytesIO
from openai import OpenAI
import pandas as pd
from PIL import Image
import re

# ---------------- Configuration ----------------
OUTPUT_FILE = "predictions.jsonl"
client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

# ---------------- OCR & Parsing -----------------
def ocr_receipt(img_bytes: bytes) -> str:
    """
    Sends an image to GPT-4o for OCR (extract text).
    """
    # Convert to base64 data URL
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    img_data_url = f"data:image/png;base64,{img_b64}"

    # ✅ Correct: 'image_url' must be an object with key 'url'
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Extract all text from this receipt image as plain text."},
                    {"type": "image_url", "image_url": {"url": img_data_url}}
                ]
            }
        ]
    )

    return response.choices[0].message.content.strip()

def parse_receipt_text(text: str):
    """
    Parse OCR text into structured JSON: items + total.
    Keeps last (current) total if crossed-out totals appear.
    """
    items = []
    total = "0.00"
    lines = text.splitlines()
    last_total_line = None

    for line in lines:
        # Detect "total" line
        if re.search(r"total", line, re.I):
            last_total_line = line.strip()
            continue

        # Try to parse item-like lines
        parts = re.findall(r"[\w\.\-]+", line)
        if len(parts) >= 4:
            try:
                name = " ".join(parts[:-3])
                qty = int(parts[-3])
                unit_price = "{:.2f}".format(float(parts[-2]))
                line_total = "{:.2f}".format(float(parts[-1]))
                items.append({
                    "name": name,
                    "qty": qty,
                    "unit_price": unit_price,
                    "line_total": line_total
                })
            except ValueError:
                continue

    # Extract numeric total from last total line
    if last_total_line:
        numbers = re.findall(r"\d+\.\d{2}", last_total_line)
        if numbers:
            total = numbers[-1]

    return {"items": items, "total": total}

def save_prediction(pred: dict):
    """
    Save structured prediction to local .jsonl file.
    """
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(pred, ensure_ascii=False) + "\n")

# ---------------- Streamlit UI ------------------
def main():
    st.title("🧾 Receipt OCR with GPT-4o")

    uploaded_file = st.file_uploader("Upload a PNG/JPG receipt", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Receipt", use_column_width=True)

        if st.button("Extract & Parse"):
            with st.spinner("Extracting text using GPT-4o..."):
                # Convert image to bytes
                buf = BytesIO()
                img.save(buf, format="PNG")
                img_bytes = buf.getvalue()

                # Step 1: OCR using GPT-4o
                text = ocr_receipt(img_bytes)
                st.subheader("Raw OCR Text")
                st.text_area("OCR Output", value=text, height=200)

                # Step 2: Parse structured info
                print("text:", text)
                print(50*"*")
                result = parse_receipt_text(text)

                # Step 3: Save prediction
                save_prediction(result)

                # Step 4: Display JSON
                st.subheader("Structured JSON Output")
                st.json(result)

                # Step 5: Display Table
                if result["items"]:
                    st.subheader("Line Items")
                    st.table(pd.DataFrame(result["items"]))

if __name__ == "__main__":
    main()
