# visualize.py

import pickle
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def visualize():
    # --- Muat Hasil yang Sudah Diproses ---
    input_filepath = 'results.pkl'
    try:
        with open(input_filepath, 'rb') as f:
            data = pickle.load(f)
        
        chunks = data['chunks']
        chunk_embeddings = data['embeddings']
        print(f"Berhasil memuat {len(chunks)} chunk dari '{input_filepath}'")

    except FileNotFoundError:
        print(f"Error: File '{input_filepath}' tidak ditemukan.")
        print("Pastikan Anda sudah menjalankan main.py terlebih dahulu.")
        return
    
    # --- Reduksi Dimensi ---
    print("Melakukan reduksi dimensi dengan PCA...")
    pca = PCA(n_components=2, random_state=42)
    chunk_embeddings_2d = pca.fit_transform(chunk_embeddings)

    # --- Membuat Plot ---
    print("Membuat plot visualisasi...")
    plt.figure(figsize=(12, 10))
    plt.scatter(chunk_embeddings_2d[:, 0], chunk_embeddings_2d[:, 1], alpha=0.7, s=50)
    plt.title('Visualisasi Semantic Chunks (PCA)', fontsize=16)
    plt.xlabel('Komponen PCA 1', fontsize=12)
    plt.ylabel('Komponen PCA 2', fontsize=12)
    plt.grid(True)
    plt.show()

if __name__ == '__main__':
    visualize()