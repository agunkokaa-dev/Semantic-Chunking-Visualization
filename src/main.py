import re
import numpy as np
import pickle
import nltk
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

print("Semua library berhasil diimpor.")

from preprocess import cleaned_text

def main():


    pdf_path = r"D:\AI\Project Learning AI\Natural Langguage Prosescing\RAG PROJECT\Chungking\semantic chungking dan visualisasi\data\Emerging_Tech_Bitcoin_Crypto.pdf"
    clean_text = cleaned_text(pdf_path)

    if not clean_text:
        print("Proses dihentikan karena tidak ada teks yang bisa diolah.")
        return
    
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
         nltk.download('punkt')
    
    sentence = nltk.sent_tokenize(clean_text)
    print(f"dokumen dipecah menjadi{len(sentence)}kalimat")

    model_name = "all-MiniLM-L6-v2"
    print(f"memuat model embeding{model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentence , show_progress_bar=True)

    print("Memulai proses semantic chunking...")
    similarities = [cosine_similarity([embeddings[i]], [embeddings[i+1]])[0][0] for i in range(len(embeddings)-1)]
    percentile_threshold = np.percentile(similarities, 10)
    print(f"Threshold similarity (persentil ke-10): {percentile_threshold:.4f}")

    chunks = []
    current_chunk = [sentence[0]]
    for i in range(len(similarities)):
        if similarities[i] < percentile_threshold:
            chunks.append("".join(current_chunk))
            current_chunk = [sentence[i+1]]
        else:
           current_chunk = [sentence[i+1]]
    chunks.append(" ".join(current_chunk))
    print(f"Berhasil membuat {len(chunks)} chunk.")
    

     # --- Menyimpan Hasil ---
    print("Membuat embedding untuk setiap chunk...")
    chunk_embeddings = model.encode(chunks, show_progress_bar=True)

    output_filepath = 'results.pkl'
    with open(output_filepath, 'wb') as f:
        pickle.dump({'chunks': chunks, 'embeddings': chunk_embeddings}, f)
    
    print(f"Hasil chunking dan embedding telah disimpan ke '{output_filepath}'")
    print("Jalankan visualize.py untuk melihat hasilnya.")








if __name__ == '__main__':
    main()

