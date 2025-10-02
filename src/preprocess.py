from PyPDF2 import PdfReader
import re
import nltk

pdf_path = r'D:\AI\Project Learning AI\Natural Langguage Prosescing\RAG PROJECT\Chungking\semantic chungking dan visualisasi\data\Emerging_Tech_Bitcoin_Crypto.pdf'
print(f'membaca pdf {pdf_path}')

print('teks telah dibersihkan')

def cleaned_text(odf_path : str) ->str:
    print('membaca pdf path')
    try :
        reader = PdfReader(pdf_path)
        raw_text = ""
        for page in reader.pages:
            raw_text += page.extract_text()
        print(f"Berhasil mengekstrak {len(raw_text)} karakter.")

        cleaned_text = re.sub(r'\n\s*\n', ' ', raw_text)
        cleaned_text = re.sub(r'\n', ' ', cleaned_text)
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
        print("teks berhasil dibersihkan")
        return cleaned_text 
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan di path '{pdf_path}'")
        return ""
    except Exception as e:
        print(f"Terjadi error: {e}")
        return ""
if __name__ == '__main__':
    text = cleaned_text('bitcoin.pdf')
    if text:
        print("\nContoh Teks Bersih (500 karakter pertama):")
        print(text[:500])