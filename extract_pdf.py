import sys

try:
    from pypdf import PdfReader
    reader = PdfReader("/Users/dbelyi/lesha/Fine-Tuning.pdf")
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    print(text)
except ImportError:
    print("Could not import pypdf. Please ensure it is installed.")
except Exception as e:
    print(f"Error during extraction: {e}")
