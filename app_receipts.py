"""
Streamlit App — Task 3: Receipt OCR + Parsing with GPT-4o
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

# ---------------- Helper: JSON-safe extraction ----------------
def extract_json_from_text(text: str):
    """
    Extracts the first valid JSON object from a text string.

    This function scans a string (typically a model response) and attempts to
    locate and parse the first JSON object within it. It is useful when the
    model response includes extra text or formatting before or after the JSON.

    Args:
        text (str): The raw text output potentially containing JSON.

    Returns:
        dict or None: 
            - A Python dictionary parsed from the first valid JSON object found.
            - None if no valid JSON object can be extracted or decoding fails.

    Example:
        >>> text = "Here is the result:\\n{\\\"a\\\": 1, \\\"b\\\": 2}\\nThank you!"
        >>> extract_json_from_text(text)
        {'a': 1, 'b': 2}
    """

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ---------------- OCR + Parsing in one step -----------------
def ocr_and_parse_receipt(img_bytes: bytes):

    """
    Performs OCR and structured parsing of a receipt image using GPT-4o.

    This function sends a receipt image to GPT-4o and instructs it to:
    1. Extract all visible text from the image (OCR).
    2. Identify line items (name, quantity, unit price, and line total).
    3. Identify the current total amount, ignoring crossed-out totals.
    4. Return both the raw extracted text and structured JSON data.

    Args:
        img_bytes (bytes): The raw image data of the receipt in bytes format.

    Returns:
        dict: A dictionary containing two keys:
            - "extracted_text" (str): The full OCR text extracted from the image.
            - "structured_data" (dict): Parsed receipt information containing:
                - "items" (list[dict]): List of line items with fields:
                    - name (str)
                    - qty (int)
                    - unit_price (str)
                    - line_total (str)
                - "total" (str): The current total amount on the receipt.

    Raises:
        ValueError: If no valid JSON could be extracted from the model response.

    Example:
        >>> with open("receipt.png", "rb") as f:
        ...     result = ocr_and_parse_receipt(f.read())
        >>> result["structured_data"]["total"]
        '12.30'
    """

    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    img_data_url = f"data:image/png;base64,{img_b64}"

    prompt = """
You are a vision model that extracts structured data from receipts.

1. Read all visible text clearly (do OCR).
2. Identify the line items (name, quantity, unit_price, line_total).
3. Identify the *current* total amount (ignore crossed-out ones).
4. Return both:
   - the full extracted text under "extracted_text"
   - the parsed information under "structured_data"

Return ONLY valid JSON in this format:
{
  "extracted_text": "...",
  "structured_data": {
    "items": [
      {"name": "...", "qty": 1, "unit_price": "1.50", "line_total": "1.50"}
    ],
    "total": "12.30"
  }
}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": img_data_url}},
                ],
            }
        ],
    )

    json_text = response.choices[0].message.content.strip()
    data = extract_json_from_text(json_text)

    if not data:
        raise ValueError("No valid JSON found in model response:\n" + json_text)

    return data


# ---------------- Save Predictions -----------------
def save_prediction(pred: dict):
    """
    Saves a structured prediction dictionary to a local JSON Lines (.jsonl) file.

    Each prediction is appended as a separate JSON object on a new line,
    allowing incremental logging of results from multiple runs.

    Args:
        pred (dict): The structured prediction data to be saved. 
            Typically includes keys such as "items" (list of line items)
            and "total" (str or float).

    Side Effects:
        - Appends the serialized JSON representation of `pred` to the
          `OUTPUT_FILE` defined at the top of the script.

    Returns:
        None
    """

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(pred, ensure_ascii=False) + "\n")


# ---------------- Streamlit UI ------------------
def main():

    """
    Launches the Streamlit interface for performing OCR and structured parsing
    of receipt images using GPT-4o.

    This function provides an interactive web interface where users can upload
    a receipt image (PNG or JPG). It sends the uploaded image to the
    `ocr_and_parse_receipt()` function, which uses a hosted GPT-4o vision model
    to extract and parse text into structured data (items and total).
    The results are displayed as plain text, structured JSON, and a formatted
    table, and each prediction is appended to a local `.jsonl` file.

    Workflow:
        1. User uploads a receipt image.
        2. The image is displayed in the Streamlit app.
        3. When "Extract & Parse" is clicked:
            - The image is converted to bytes.
            - The model extracts and parses text.
            - Results are displayed and saved.

    Displays:
        - Extracted raw text from OCR.
        - Parsed structured JSON.
        - Tabular view of line items (if any).

    Side Effects:
        - Writes the structured prediction to a local `predictions.jsonl` file.

    Returns:
        None
    """

    st.title("Receipt OCR + Parsing with GPT-4o")

    uploaded_file = st.file_uploader("Upload a PNG/JPG receipt", type=["png", "jpg", "jpeg"])

    if uploaded_file:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Receipt", use_column_width=True)

        if st.button("Extract & Parse"):
            with st.spinner("Processing receipt with GPT-4o..."):
                buf = BytesIO()
                img.save(buf, format="PNG")
                img_bytes = buf.getvalue()

                # Step 1: GPT-4o OCR + Parsing
                result = ocr_and_parse_receipt(img_bytes)

                extracted_text = result.get("extracted_text", "")
                structured = result.get("structured_data", {})

                # Step 2: Display results
                st.subheader("Extracted Text")
                st.text_area("Raw OCR Output", value=extracted_text, height=200)

                st.subheader("Structured JSON Output")
                st.json(structured)

                # Step 3: Display items as a table
                if structured.get("items"):
                    st.subheader("Line Items")
                    st.table(pd.DataFrame(structured["items"]))

                # Step 4: Save
                save_prediction(structured)


if __name__ == "__main__":
    main()
