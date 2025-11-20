"""
Configuración central del sistema de clustering de fotografías.
Ajusta estos parámetros según tus necesidades.
"""
import torch

class Config:
    """Configuración del pipeline completo"""
    
    # ==================== PROCESAMIENTO DE IMÁGENES ====================
    IMAGE_SIZE = 256  # Tamaño estándar para ResNet (Aumentado para más detalle)
    IMAGE_CHANNELS = 3  # RGB (3 canales de color)
    BATCH_SIZE = 32  # Tamaño del batch para procesamiento
    SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    # ==================== CLUSTERING ====================
    MIN_CLUSTER_SIZE = 3  # Mínimo de fotos para formar un cluster
    MIN_SAMPLES = 2  # Mínimo de vecinos para considerar un punto como core
    # Estos parámetros de HDBSCAN determinan la granularidad del clustering
    
    # ==================== HARDWARE ====================
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4  # Workers para DataLoader (carga de imágenes en paralelo)
    
    # ==================== SALIDA ====================
    OUTPUT_DIR = 'backend/output'  # Directorio para resultados
    SAVE_EMBEDDINGS = True  # Guardar embeddings para reutilización
    SAVE_VISUALIZATIONS = True  # Guardar gráficos de los clusters
    
    # ==================== CONFIGURACIÓN ====================
    EMBEDDINGS_PATH = None  # Desactivar caché por defecto para ejecuciones dinámicas
    EMBEDDINGS_META = None
    USE_FAISS = False  # Usar Faiss para búsqueda de vecinos (opcional)
    FAISS_INDEX_PATH = "data/caltech/faiss_index.bin"  # Ruta al índice Faiss

    # ==================== DEBUG ====================
    VERBOSE = True  # Mostrar información detallada durante ejecución

# Instancia global de configuración
config = Config()
