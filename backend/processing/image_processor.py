"""
Procesador de imágenes: carga y preprocesamiento de fotografías.
"""
import os
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm


class PhotoDataset(Dataset):
    def __init__(self, image_paths: List[str], transform=None):
        self.image_paths = image_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            with Image.open(img_path) as img:
                img.thumbnail((1024, 1024))
                image = img.convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, img_path
        
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            if self.transform:
                return torch.zeros(3, 128, 128), img_path
            else:
                return Image.new('RGB', (128, 128)), img_path


class ImageProcessor:
    def __init__(self, config):
        self.config = config
        self.image_paths = []
        
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])
    
    def load_images_from_folder(self, folder_path: str) -> int:
        folder = Path(folder_path)
        
        if not folder.exists():
            raise ValueError(f"Folder {folder_path} does not exist")
        
        self.image_paths = []
        for ext in self.config.SUPPORTED_FORMATS:
            self.image_paths.extend(folder.rglob(f'*{ext}'))
            self.image_paths.extend(folder.rglob(f'*{ext.upper()}'))
        
        self.image_paths = [str(path) for path in self.image_paths]
        
        if self.config.VERBOSE:
            print(f"Found {len(self.image_paths)} images")
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {folder_path}")
        
        return len(self.image_paths)
    
    def get_dataloader(self, batch_size: Optional[int] = None, shuffle: bool = False) -> DataLoader:
        if len(self.image_paths) == 0:
            raise ValueError("No images loaded. Run load_images_from_folder first.")
        
        batch_size = batch_size or self.config.BATCH_SIZE
        
        dataset = PhotoDataset(self.image_paths, transform=self.transform)
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True if self.config.DEVICE == 'cuda' else False
        )
        
        return dataloader
    
    def get_image_paths(self) -> List[str]:
        return self.image_paths
    
    def validate_images(self) -> Tuple[List[str], List[str]]:
        valid_paths = []
        invalid_paths = []
        
        for img_path in tqdm(self.image_paths, desc="Validating"):
            try:
                with Image.open(img_path) as img:
                    img.verify()
                valid_paths.append(img_path)
            except Exception as e:
                invalid_paths.append(img_path)
        
        return valid_paths, invalid_paths
    
    def get_statistics(self) -> dict:
        stats = {
            'total_images': len(self.image_paths),
            'formats': {},
            'sample_paths': self.image_paths[:5]
        }
        
        for path in self.image_paths:
            ext = Path(path).suffix.lower()
            stats['formats'][ext] = stats['formats'].get(ext, 0) + 1
        
        return stats
