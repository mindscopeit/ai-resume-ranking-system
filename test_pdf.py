# test_pdf.py

import sys
import io

# Try to import PDF libraries
try:
    import pdfplumber
    print("✅ pdfplumber is installed")
except ImportError:
    pdfplumber = None
    print("❌ pdfplumber not installed")

try:
    import PyPDF2
    print("✅ PyPDF2 is installed")
except ImportError:
    PyPDF2 = None
    print("❌ PyPDF2 not installed")

# Try OCR
try:
    import pytesseract
    from pdf2image import convert_from_bytes
    print("✅ OCR dependencies are installed")
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("❌ OCR dependencies not installed")

def extract_with_pdfplumber(pdf_bytes):
    if not pdfplumber:
        return None
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            text = ""
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                    print(f"  pdfplumber page {i+1}: {len(page_text)} chars")
                else:
                    print(f"  pdfplumber page {i+1}: no text")
            return text.strip() or None
    except Exception as e:
        print(f"pdfplumber error: {e}")
        return None

def extract_with_pypdf2(pdf_bytes):
    if not PyPDF2:
        return None
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text = ""
        for i, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                    print(f"  PyPDF2 page {i+1}: {len(page_text)} chars")
                else:
                    print(f"  PyPDF2 page {i+1}: no text")
            except Exception as e:
                print(f"  PyPDF2 page {i+1} error: {e}")
        return text.strip() or None
    except Exception as e:
        print(f"PyPDF2 error: {e}")
        return None

def extract_with_ocr(pdf_bytes):
    if not OCR_AVAILABLE:
        return None
    try:
        images = convert_from_bytes(pdf_bytes)
        text = ""
        for i, img in enumerate(images):
            page_text = pytesseract.image_to_string(img)
            if page_text.strip():
                text += page_text + "\n"
                print(f"  OCR image {i+1}: {len(page_text)} chars")
            else:
                print(f"  OCR image {i+1}: no text")
        return text.strip() or None
    except Exception as e:
        print(f"OCR error: {e}")
        return None

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_pdf.py <path_to_pdf>")
        return

    pdf_path = sys.argv[1]
    print(f"\n📄 Testing PDF: {pdf_path}")

    try:
        with open(pdf_path, 'rb') as f:
            pdf_bytes = f.read()
        print(f"📏 PDF size: {len(pdf_bytes)} bytes")
    except Exception as e:
        print(f"❌ Cannot read file: {e}")
        return

    # Try each method
    text = extract_with_pdfplumber(pdf_bytes)
    if text:
        print("\n✅ pdfplumber succeeded!")
        print("First 500 chars of extracted text:\n")
        print(text[:500])
        return

    text = extract_with_pypdf2(pdf_bytes)
    if text:
        print("\n✅ PyPDF2 succeeded!")
        print("First 500 chars of extracted text:\n")
        print(text[:500])
        return

    text = extract_with_ocr(pdf_bytes)
    if text:
        print("\n✅ OCR succeeded!")
        print("First 500 chars of extracted text:\n")
        print(text[:500])
        return

    print("\n❌ All extraction methods failed. No text could be extracted.")
    print("   This PDF may be damaged, encrypted, or truly image-based without proper OCR setup.")

if __name__ == "__main__":
    main()