# utils.py

import re
import pdfplumber
import pytesseract
from docx import Document
import datefinder
from typing import Optional, List
from datetime import datetime

# Set Tesseract path if needed (Windows)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text_from_txt(file) -> str:
    try:
        return file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        raise Exception(f"TXT extraction failed: {str(e)}")

def extract_text_from_pdf(file) -> str:
    file.seek(0)
    text = ""
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                else:
                    # Fallback to OCR
                    page_image = page.to_image(resolution=300).original
                    text += pytesseract.image_to_string(page_image) + "\n"
        if not text.strip():
            raise Exception("No text could be extracted from the PDF (it may be blank).")
        return text
    except Exception as e:
        raise Exception(f"PDF extraction failed: {str(e)}")

def extract_text_from_docx(file) -> str:
    try:
        doc = Document(file)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip() != ""])
    except Exception as e:
        raise Exception(f"DOCX extraction failed: {str(e)}")

def extract_text(uploaded_file) -> Optional[str]:
    filename = uploaded_file.name.lower()
    try:
        if filename.endswith(".txt"):
            return extract_text_from_txt(uploaded_file)
        elif filename.endswith(".pdf"):
            return extract_text_from_pdf(uploaded_file)
        elif filename.endswith(".docx"):
            return extract_text_from_docx(uploaded_file)
        else:
            raise Exception(f"Unsupported file type: {filename}. Please upload .txt, .pdf, or .docx.")
    except Exception as e:
        raise Exception(f"Could not extract text: {str(e)}")

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\.\-@]', '', text)
    return text.strip().lower()

def extract_emails(text: str) -> List[str]:
    pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    return re.findall(pattern, text)

def extract_phone_numbers(text: str) -> List[str]:
    pattern = r'\b\d{10}\b|\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'
    return re.findall(pattern, text)

def extract_location(text: str) -> str:
    lines = text.split('\n')[:20]
    for line in lines:
        match = re.search(r'\b([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)?),\s*([A-Z]{2})\b', line)
        if match:
            return f"{match.group(1)}, {match.group(2)}"
    return "Not found"

def extract_years_experience(text: str) -> float:
    import re
    from dateutil import parser
    from datetime import datetime

    current_date = datetime.now()
    total_days = 0
    found_ranges = []

    # More flexible date range patterns
    patterns = [
        r'([A-Za-z]{3,9}\s+\d{4})\s*[-–—to]+\s*([A-Za-z]{3,9}\s+\d{4}|present|current)',
        r'(\d{1,2}/\d{4})\s*[-–—to]+\s*(\d{1,2}/\d{4}|present|current)',
        r'(\d{4})\s*[-–—to]+\s*(\d{4}|present|current)'
    ]

    seen = set()

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            start_str, end_str = match.groups()
            pair = (start_str.lower(), end_str.lower())

            if pair in seen:
                continue
            seen.add(pair)

            try:
                # Parse start date
                if re.fullmatch(r'\d{4}', start_str):
                    start_date = datetime(int(start_str), 1, 1)
                elif re.fullmatch(r'\d{1,2}/\d{4}', start_str):
                    start_date = datetime.strptime(start_str, "%m/%Y")
                else:
                    start_date = parser.parse(start_str, fuzzy=True)

                # Parse end date
                if end_str.lower() in ("present", "current"):
                    end_date = current_date
                elif re.fullmatch(r'\d{4}', end_str):
                    end_date = datetime(int(end_str), 12, 31)
                elif re.fullmatch(r'\d{1,2}/\d{4}', end_str):
                    end_date = datetime.strptime(end_str, "%m/%Y")
                else:
                    end_date = parser.parse(end_str, fuzzy=True)

                if end_date > start_date:
                    total_days += (end_date - start_date).days
                    found_ranges.append((start_str, end_str))

            except Exception:
                continue

    if total_days > 0:
        total_years = total_days / 365.25
        return round(min(total_years, 50.0), 1)

    # Better fallback using all full years
    years_raw = re.findall(r'\b(?:19|20)\d{2}\b', text)
    if years_raw:
        years = [int(y) for y in years_raw if 1950 <= int(y) <= current_date.year + 1]
        if len(years) >= 2:
            span = max(years) - min(years)
            return float(span)

    return 0.0
def extract_education_level(text: str) -> int:
    text_lower = text.lower()
    if any(term in text_lower for term in ['phd', 'doctorate']):
        return 4
    elif any(term in text_lower for term in ['master', 'mba', 'm.sc', 'm.tech']):
        return 3
    elif any(term in text_lower for term in ['bachelor', 'b.tech', 'b.sc', 'ba']):
        return 2
    elif any(term in text_lower for term in ['high school', 'diploma', 'associate']):
        return 1
    else:
        return 0

def extract_certifications(text: str, cert_list: List[str]) -> int:
    text_lower = text.lower()
    return sum(1 for cert in cert_list if cert.lower() in text_lower)

def extract_skills_from_text(text: str, skill_list: List[str]) -> List[str]:
    text_lower = text.lower()
    return [skill for skill in skill_list if skill.lower() in text_lower]

def extract_required_experience(jd_text: str) -> float:
    jd_lower = jd_text.lower()
    patterns = [
        r'(\d+)\s*\+\s*years?',
        r'minimum\s*(\d+)\s*years?',
        r'at least\s*(\d+)\s*years?',
        r'(\d+)\s*years? of experience'
    ]
    for pattern in patterns:
        match = re.search(pattern, jd_lower)
        if match:
            return float(match.group(1))
    match = re.search(r'(\d+)\s*years?', jd_lower)
    if match:
        return float(match.group(1))
    return 0.0

def extract_required_education(jd_text: str) -> int:
    jd_lower = jd_text.lower()
    if any(term in jd_lower for term in ['phd', 'doctorate']):
        return 4
    elif any(term in jd_lower for term in ['master', 'mba', 'm.sc', 'm.tech']):
        return 3
    elif any(term in jd_lower for term in ['bachelor', 'b.tech', 'b.sc', 'ba']):
        return 2
    elif any(term in jd_lower for term in ['high school', 'diploma', 'associate']):
        return 1
    return 0