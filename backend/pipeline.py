"""
Pipeline completo: orquesta todo el proceso de clustering de fotografías.
"""
import os
import json
import numpy as np
import torch
import torch.optim as optim
from torchvision import models, transforms
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Optional

from config import config
from processing.image_processor import ImageProcessor
from clustering.cluster_engine import ClusterEngine


class PhotoClusteringPipeline:
    """
    Pipeline completo para clustering de fotografías usando ResNet50.
    """
    
    def __init__(self, config_obj=None):
        """
        Args:
            config_obj: Objeto de configuración (usa default si es None)
        """
        self.config = config_obj or config
        self.device = torch.device(self.config.DEVICE)
        
        # Componentes del pipeline
        self.image_processor = ImageProcessor(self.config)
        self.cluster_engine = ClusterEngine(self.config)
        
        # Datos
        self.embeddings = None
        self.image_paths = []
        
        # Progreso
        self.current_progress = 0
        self.current_eta = 0
        
        if self.config.VERBOSE:
            print(f"Photo Clustering Pipeline (ResNet50) - Device: {self.device}")
    
    def load_images(self, folder_path: str):
        """
        Paso 1: Cargar imágenes desde carpeta.
        """
        print("Loading images...")
        
        # Cargar imágenes
        num_images = self.image_processor.load_images_from_folder(folder_path)
        
        # Validar integridad
        valid_paths, invalid_paths = self.image_processor.validate_images()
        
        if len(valid_paths) == 0:
            raise ValueError("No hay imágenes válidas para procesar")
        
        self.image_paths = valid_paths
        
        # Mostrar estadísticas
        stats = self.image_processor.get_statistics()
        if self.config.VERBOSE:
            print(f"Loaded {stats['total_images']} images")
        
        return num_images
    
    def generate_embeddings(self) -> np.ndarray:
        """
        Paso 2: Generar embeddings de todas las imágenes usando ResNet50.
        """
        print("Generating embeddings...")

        # Verificar si existen embeddings cacheados
        embeddings_path = getattr(self.config, 'EMBEDDINGS_PATH', None)
        if embeddings_path and os.path.exists(embeddings_path):
            print(f"Loading cached embeddings from: {embeddings_path}")
            self.embeddings = np.load(embeddings_path)
            print(f"Embeddings loaded: shape {self.embeddings.shape}")
            return self.embeddings
        
        embeddings_list = []
        
        # DataLoader sin shuffle para mantener orden
        dataloader = self.image_processor.get_dataloader(shuffle=False)

        # Cargar ResNet50 pre-entrenado
        model = models.resnet50(pretrained=True)
        model.fc = torch.nn.Identity() # Remover capa de clasificación
        model = model.to(self.device)
        model.eval()
        
        total_images = len(self.image_paths)
        processed_count = 0
        
        # Variables para seguimiento de progreso
        self.current_progress = 0
        self.current_eta = 0
        import time
        start_time = time.time()
        total_batches = len(dataloader)
        
        with torch.no_grad():
            for i, (batch_images, _) in enumerate(tqdm(dataloader, desc="Generando embeddings")):
                batch_images = batch_images.to(self.device)
                # ResNet espera normalización específica, pero asumimos que image_processor lo maneja o es suficiente
                features = model(batch_images)
                embeddings_list.append(features.cpu().numpy())
                processed_count += len(batch_images)
                
                # Actualizar progreso
                elapsed = time.time() - start_time
                self.current_progress = int((i + 1) / total_batches * 100)
                if i > 0:
                    avg_time_per_batch = elapsed / (i + 1)
                    remaining_batches = total_batches - (i + 1)
                    self.current_eta = remaining_batches * avg_time_per_batch
        
        # Concatenar todos los embeddings
        self.embeddings = np.vstack(embeddings_list)
        
        # Guardar si está configurado
        if embeddings_path and getattr(self.config, 'SAVE_EMBEDDINGS', False):
            os.makedirs(os.path.dirname(embeddings_path), exist_ok=True)
            np.save(embeddings_path, self.embeddings)
            print(f"Embeddings saved to: {embeddings_path}")

        if self.config.VERBOSE:
            print(f"Generated embeddings: {self.embeddings.shape}")
        
        return self.embeddings
    
    def cluster_images(self) -> Dict:
        """
        Paso 4: Clustering de imágenes en el espacio latente.
        """
        print("Clustering images...")
        
        if self.embeddings is None:
            raise ValueError("Debes generar embeddings primero")
        
        # Ejecutar clustering
        labels = self.cluster_engine.fit(self.embeddings)
        
        # Obtener información detallada
        cluster_info = self.cluster_engine.get_cluster_info(self.image_paths)
        
        return cluster_info
    
    def save_results(self, output_dir: Optional[str] = None) -> str:
        """
        Paso 4: Guardar todos los resultados.
        """
        print("Saving results...")
        
        output_dir = output_dir or self.config.OUTPUT_DIR
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 1. Guardar información de clusters (JSON)
        cluster_info = self.cluster_engine.get_cluster_info(self.image_paths)
        
        # Agregar metadatos
        results = {
            'metadata': {
                'num_images': len(self.image_paths),
                'embedding_dim': self.embeddings.shape[1] if self.embeddings is not None else 0,
                'num_clusters': cluster_info['num_clusters'],
                'num_outliers': cluster_info['num_outliers']
            },
            'clusters': cluster_info['clusters']
        }
        
        # Guardar JSON
        json_path = output_path / 'clustering_results.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        if self.config.VERBOSE:
            print(f"Results saved to: {json_path}")
        
        # 2. Guardar embeddings (numpy)
        if self.config.SAVE_EMBEDDINGS and self.embeddings is not None:
            embeddings_path = output_path / 'embeddings.npy'
            np.save(embeddings_path, self.embeddings)
            print(f"Embeddings saved to: {embeddings_path}")
        
        if self.config.VERBOSE:
            print(f"Pipeline completed successfully")
        
        return str(json_path)
    
    def run(self, image_folder: str, output_dir: Optional[str] = None) -> str:
        """
        Ejecuta el pipeline completo de principio a fin.
        """
        # Paso 1: Cargar imágenes
        self.load_images(image_folder)
        
        # Paso 2: Generar embeddings (ResNet50)
        self.generate_embeddings()
        
        # Paso 3: Clustering
        self.cluster_images()
        
        # Paso 4: Guardar resultados
        results_path = self.save_results(output_dir)
        
        return results_path
