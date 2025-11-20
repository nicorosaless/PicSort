"""
Motor de clustering: agrupa fotografías en el espacio latente.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
import hdbscan
import umap
from typing import Dict, List, Tuple
import warnings

# Suppress sklearn FutureWarning caused by hdbscan
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


class ClusterEngine:
    """
    Motor de clustering con UMAP + HDBSCAN.
    """
    
    def __init__(self, config):
        """
        Args:
            config: Objeto de configuración
        """
        self.config = config
        self.scaler = StandardScaler()
        self.clusterer = None
        self.labels = None
        self.embeddings = None
        self.probabilities = None  # Confianza de asignación a cada cluster
        
    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Entrena el clustering sobre los embeddings.
        """
        self.embeddings = embeddings
        n_samples = embeddings.shape[0]
        
        if self.config.VERBOSE:
            print(f"Starting clustering for {n_samples} images...")
        
        # 1. Normalizacion L2 (Crucial para similitud coseno)
        embeddings_norm = normalize(embeddings, norm='l2')
        
        # 2. Reduccion de dimensionalidad con UMAP
        if n_samples > 10:
            n_neighbors = min(n_samples - 1, 30)
            reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                n_components=5,
                min_dist=0.0,
                metric='cosine',
                random_state=42
            )
            embeddings_reduced = reducer.fit_transform(embeddings_norm)
        else:
            embeddings_reduced = embeddings_norm

        # 3. Clustering con HDBSCAN
        min_cluster_size = max(3, int(n_samples * 0.015))
        
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=2,
            cluster_selection_method='eom',
            metric='euclidean',
            prediction_data=True
        )
        
        self.labels = self.clusterer.fit_predict(embeddings_reduced)
        self.probabilities = self.clusterer.probabilities_

        # 4. Analisis y Fallback
        unique_labels = set(self.labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        ratio_outliers = np.sum(self.labels == -1) / n_samples

        # Si falla HDBSCAN (0 clusters o >80% ruido), intentar relajar parámetros o usar K-Means
        if n_clusters == 0 or ratio_outliers > 0.8:
            self.clusterer = hdbscan.HDBSCAN(
                min_cluster_size=3,
                min_samples=1,
                cluster_selection_method='leaf',
                metric='euclidean'
            )
            self.labels = self.clusterer.fit_predict(embeddings_reduced)
            self.probabilities = self.clusterer.probabilities_
            
            unique_labels = set(self.labels)
            n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
            
            # Si sigue fallando, fallback a K-Means
            if n_clusters == 0:
                estimated_k = max(3, int(np.sqrt(n_samples / 2)))
                kmeans = KMeans(n_clusters=estimated_k, random_state=42, n_init=10)
                self.labels = kmeans.fit_predict(embeddings_reduced)
                self.probabilities = np.ones(n_samples)
            
        # Reasignar outliers a clusters mas cercanos (Soft Clustering)
        if -1 in unique_labels and n_clusters > 0:
            valid_mask = self.labels != -1
            valid_embeddings = embeddings_reduced[valid_mask]
            valid_labels = self.labels[valid_mask]
            
            # Calcular centroides
            unique_valid = np.unique(valid_labels)
            centroids = np.array([
                np.mean(valid_embeddings[valid_labels == l], axis=0) 
                for l in unique_valid
            ])
            
            # Asignar outliers
            outlier_mask = self.labels == -1
            outlier_indices = np.where(outlier_mask)[0]
            
            if len(outlier_indices) > 0:
                dists = euclidean_distances(embeddings_reduced[outlier_mask], centroids)
                nearest_centroid_indices = np.argmin(dists, axis=1)
                
                for i, outlier_idx in enumerate(outlier_indices):
                    self.labels[outlier_idx] = unique_valid[nearest_centroid_indices[i]]
                    self.probabilities[outlier_idx] = 0.3
        
        return self.labels
    
    def get_cluster_info(self, image_paths: List[str]) -> Dict:
        """
        Genera información detallada sobre cada cluster.
        """
        if self.labels is None:
            raise ValueError("Debes ejecutar fit() primero")
        
        cluster_info = {
            'num_clusters': int(len(set(self.labels)) - (1 if -1 in self.labels else 0)),
            'num_outliers': int(np.sum(self.labels == -1)),
            'total_images': len(image_paths),
            'clusters': []
        }
        
        # Información por cluster
        for cluster_id in sorted(set(self.labels)):
            # Índices de imágenes en este cluster
            cluster_mask = self.labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            
            # Rutas de imágenes en este cluster
            cluster_images = [image_paths[i] for i in cluster_indices]
            
            # Probabilidades (confianza) para este cluster
            cluster_probs = self.probabilities[cluster_mask]
            
            # Embeddings de este cluster (para análisis)
            cluster_embeddings = self.embeddings[cluster_mask]
            
            # Calcular centroide del cluster
            centroid = np.mean(cluster_embeddings, axis=0).tolist()
            
            # Calcular cohesión (qué tan juntas están las fotos)
            # Distancia promedio al centroide
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            cohesion = float(np.mean(distances))
            
            cluster_data = {
                'cluster_id': int(cluster_id),
                'size': int(len(cluster_images)),
                'images': cluster_images,
                'confidence': {
                    'mean': float(np.mean(cluster_probs)),
                    'min': float(np.min(cluster_probs)),
                    'max': float(np.max(cluster_probs))
                },
                'cohesion': cohesion,  # Menor = más compacto
                'centroid': centroid,  # Centro del cluster en espacio latente
                'is_outlier_group': bool(cluster_id == -1)
            }
            
            cluster_info['clusters'].append(cluster_data)
        
        return cluster_info
    
    def get_representative_images(self, cluster_id: int, n: int = 5) -> List[int]:
        """
        Encuentra las imágenes más representativas de un cluster.
        """
        if self.labels is None or self.embeddings is None:
            raise ValueError("Debes ejecutar fit() primero")
        
        # Obtener embeddings del cluster
        cluster_mask = self.labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        cluster_embeddings = self.embeddings[cluster_mask]
        
        if len(cluster_embeddings) == 0:
            return []
        
        # Calcular centroide
        centroid = np.mean(cluster_embeddings, axis=0)
        
        # Calcular distancias al centroide
        distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        
        # Obtener índices de las n imágenes más cercanas
        closest_indices = np.argsort(distances)[:n]
        
        # Mapear a índices originales
        representative_indices = cluster_indices[closest_indices]
        
        return representative_indices.tolist()
    
    def get_cluster_similarities(self) -> np.ndarray:
        """
        Calcula matriz de similitud entre clusters.
        """
        if self.labels is None or self.embeddings is None:
            raise ValueError("Debes ejecutar fit() primero")
        
        # Obtener clusters válidos (excluyendo outliers)
        unique_labels = sorted([l for l in set(self.labels) if l != -1])
        num_clusters = len(unique_labels)
        
        if num_clusters == 0:
            return np.array([])
        
        # Calcular centroides de cada cluster
        centroids = []
        for cluster_id in unique_labels:
            cluster_mask = self.labels == cluster_id
            cluster_embeddings = self.embeddings[cluster_mask]
            centroid = np.mean(cluster_embeddings, axis=0)
            centroids.append(centroid)
        
        centroids = np.array(centroids)
        
        # Calcular distancias entre centroides
        from scipy.spatial.distance import cdist
        distances = cdist(centroids, centroids, metric='euclidean')
        
        # Convertir a similitud (1 / (1 + distancia))
        similarities = 1 / (1 + distances)
        
        return similarities
    
    def reduce_dimensions_for_viz(self, n_components: int = 2) -> np.ndarray:
        """
        Reduce dimensionalidad de embeddings para visualización.
        """
        if self.embeddings is None:
            raise ValueError("Debes ejecutar fit() primero")
        
        pca = PCA(n_components=n_components)
        embeddings_reduced = pca.fit_transform(self.embeddings)
        
        if self.config.VERBOSE:
            variance_explained = np.sum(pca.explained_variance_ratio_)
            print(f"   PCA: {variance_explained*100:.1f}% variance explained with {n_components} components")
        
        return embeddings_reduced
