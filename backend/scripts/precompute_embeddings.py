import sys
import os
import argparse
import numpy as np
import torch
from torchvision import models, transforms
from pathlib import Path
from tqdm import tqdm

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import config
from processing.image_processor import ImageProcessor

def precompute_embeddings(dataset_path, output_path, device='cuda'):
    print(f"Precomputing embeddings from {dataset_path}")
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    model = models.resnet50(pretrained=True)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    image_processor = ImageProcessor(config)
    image_processor.load_images_from_folder(dataset_path)
    loader = image_processor.get_dataloader(shuffle=False)

    embeddings = []
    paths = []

    with torch.no_grad():
        for imgs, pths in tqdm(loader, desc="Processing", unit="batch"):
            imgs = imgs.to(device)
            feats = model(imgs).cpu().numpy()
            embeddings.append(feats)
            paths.extend(pths)
    
    if not embeddings:
        print("No embeddings generated.")
        return

    embeddings = np.vstack(embeddings).astype('float32')
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, embeddings)
    
    paths_file = os.path.splitext(output_path)[0] + '_paths.txt'
    with open(paths_file, 'w') as f:
        f.write('\n'.join(paths))
        
    print(f"Saved {len(embeddings)} embeddings to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precomputar embeddings usando ResNet50")
    parser.add_argument("--dataset", type=str, required=True, help="Ruta al dataset de imágenes")
    parser.add_argument("--out", type=str, required=True, help="Ruta de salida para el archivo .npy")
    parser.add_argument("--device", type=str, default="cuda", help="Dispositivo (cuda/cpu/mps)")
    
    args = parser.parse_args()
    
    precompute_embeddings(args.dataset, args.out, args.device)
