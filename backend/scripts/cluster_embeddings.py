import sys
import os
import argparse
import json
import numpy as np
from sklearn.decomposition import PCA
import hdbscan

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def cluster_embeddings(embeddings_path, output_path, min_cluster_size=5, min_samples=2, n_pca=50):
    print(f"Clustering embeddings from {embeddings_path}")
    
    if not os.path.exists(embeddings_path):
        print(f"File not found: {embeddings_path}")
        return

    embeddings = np.load(embeddings_path)
    
    paths_file = os.path.splitext(embeddings_path)[0] + '_paths.txt'
    paths = []
    if os.path.exists(paths_file):
        with open(paths_file, 'r') as f:
            paths = [line.strip() for line in f.readlines()]
    else:
        paths = [str(i) for i in range(len(embeddings))]

    if n_pca > 0 and embeddings.shape[1] > n_pca:
        pca = PCA(n_components=n_pca)
        X = pca.fit_transform(embeddings)
    else:
        X = embeddings

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(X)
    
    unique_labels = set(labels)
    clusters = {}
    
    for label in unique_labels:
        label_str = str(label)
        indices = np.where(labels == label)[0]
        cluster_paths = [paths[i] for i in indices]
        clusters[label_str] = cluster_paths
        
    num_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    num_outliers = len(clusters.get('-1', []))
    
    print(f"Found {num_clusters} clusters, {num_outliers} outliers")

    results = {
        'metadata': {
            'num_images': len(embeddings),
            'num_clusters': num_clusters,
            'num_outliers': num_outliers,
            'parameters': {
                'min_cluster_size': min_cluster_size,
                'min_samples': min_samples,
                'pca_components': n_pca
            }
        },
        'clusters': clusters
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        
    print(f"Results saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clusterizar embeddings precomputados")
    parser.add_argument("--embeddings", type=str, required=True, help="Ruta al archivo .npy de embeddings")
    parser.add_argument("--output", type=str, required=True, help="Ruta de salida para el JSON")
    parser.add_argument("--min_cluster_size", type=int, default=5, help="Mínimo tamaño de cluster")
    parser.add_argument("--min_samples", type=int, default=2, help="Mínimo de muestras para core point")
    parser.add_argument("--pca", type=int, default=50, help="Componentes PCA (0 para desactivar)")
    
    args = parser.parse_args()
    
    cluster_embeddings(args.embeddings, args.output, args.min_cluster_size, args.min_samples, args.pca)
