import reflex as rx
import asyncio
import base64
import io
import logging
import zipfile
import os
import sys
import shutil
import tempfile
import json
import numpy as np
import uuid
from PIL import Image

# Add backend to path
BACKEND_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../backend'))
if BACKEND_PATH not in sys.path:
    sys.path.append(BACKEND_PATH)

try:
    from pipeline import PhotoClusteringPipeline
    from config import config as backend_config
except ImportError as e:
    logging.error(f"Error importing backend: {e}")


class UploadState(rx.State):
    """State to manage photo uploads and clustering UI."""

    image_previews: list[str] = []
    uploaded_file_paths: list[str] = []
    uploading: bool = False
    processing: bool = False
    upload_progress: int = 0
    status_message: str = ""
    MAX_FILES = 500
    clustering_progress: int = 0
    cluster_results: list[int] = []
    clusters: dict[int, list[str]] = {}
    cluster_indices: dict[int, list[int]] = {} # Store indices of images in each cluster for original file lookup
    cluster_names: dict[int, str] = {}

    @rx.var
    def sorted_clusters(self) -> list[tuple[int, list[str]]]:
        """Return clusters sorted by cluster ID."""
        return sorted(self.clusters.items())

    @rx.var
    def photo_count(self) -> int:
        return len(self.image_previews)

    @rx.var
    def can_cluster(self) -> bool:
        return len(self.image_previews) > 1 and (not self.uploading) and (not self.processing)

    def set_cluster_name(self, cluster_id: int, name: str):
        """Set the name for a cluster."""
        self.cluster_names[cluster_id] = name

    @rx.event
    async def handle_upload(self, files: list[rx.UploadFile]):
        """Handle the upload of up to 500 image files."""
        if len(self.image_previews) + len(files) > self.MAX_FILES:
            yield rx.toast.error(
                f"Cannot upload more than {self.MAX_FILES} photos in total."
            )
            return
        
        self.uploading = True
        self.status_message = "Starting upload..."
        
        # Ensure upload directory exists
        upload_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploaded_files")
        os.makedirs(upload_dir, exist_ok=True)

        total_files = len(files)
        for i, file in enumerate(files):
            try:
                upload_data = await file.read()
                filename = file.filename
                
                # 1. Save original file to disk immediately
                file_path = os.path.join(upload_dir, filename)
                # Handle duplicate filenames
                if os.path.exists(file_path):
                    base, ext = os.path.splitext(filename)
                    file_path = os.path.join(upload_dir, f"{base}_{len(self.uploaded_file_paths)}{ext}")
                
                with open(file_path, "wb") as f:
                    f.write(upload_data)
                
                self.uploaded_file_paths.append(file_path)

                # 2. Generate thumbnail for UI (Optimization)
                # Use PIL to create a small thumbnail
                try:
                    with Image.open(io.BytesIO(upload_data)) as img:
                        # Convert to RGB if necessary
                        if img.mode in ('RGBA', 'P'):
                            img = img.convert('RGB')
                        
                        # Create thumbnail (600x600 for better quality)
                        img.thumbnail((600, 600))
                        
                        # Save thumbnail to buffer
                        thumb_buffer = io.BytesIO()
                        img.save(thumb_buffer, format="JPEG", quality=85)
                        thumb_data = thumb_buffer.getvalue()
                        
                        # Create data URL for frontend
                        encoded_data = base64.b64encode(thumb_data).decode("utf-8")
                        data_url = f"data:image/jpeg;base64,{encoded_data}"
                        self.image_previews.append(data_url)
                except Exception as e:
                    logging.error(f"Error creating thumbnail for {filename}: {e}")
                    # Fallback: use a placeholder or the original if small enough? 
                    # For now, just append a placeholder or skip preview
                    self.image_previews.append("") 

                # Update progress
                self.upload_progress = int((i + 1) / total_files * 100)
                self.status_message = f"Uploading {i + 1}/{total_files} images..."
                yield
                
            except Exception as e:
                logging.error(f"Error uploading file {file.filename}: {e}")
        
        self.uploading = False
        self.upload_progress = 0
        self.status_message = "Ready to cluster"

    @rx.event
    def clear_photos(self):
        """Clear all uploaded photos and results."""
        self.image_previews = []
        self.uploaded_file_paths = []
        self.processing = False
        self.clustering_progress = 0
        self.cluster_results = []
        self.clusters = {}
        self.cluster_names = {}
        self.status_message = ""
        
        # Clean up uploaded files directory
        upload_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploaded_files")
        if os.path.exists(upload_dir):
            try:
                shutil.rmtree(upload_dir)
                os.makedirs(upload_dir, exist_ok=True)
            except Exception as e:
                logging.error(f"Error clearing upload dir: {e}")

    @rx.event(background=True)
    async def download_all_grouped(self):
        """Download all clusters as a single ZIP file with folders using ORIGINAL files."""
        async with self:
            if not self.clusters:
                yield rx.toast.error("No clusters to download.")
                return
            
            # Prepare data for zipping
            # Map cluster_id -> (folder_name, list_of_indices)
            clusters_data = {}
            for cid, indices in self.cluster_indices.items():
                folder_name = self.cluster_names.get(cid, f"Cluster {cid + 1}")
                clusters_data[cid] = (folder_name, indices)

        # Create downloads directory in assets
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets")
        downloads_dir = os.path.join(assets_dir, "downloads")
        os.makedirs(downloads_dir, exist_ok=True)

        # Generate unique filename
        zip_filename = f"grouped_photos_{uuid.uuid4()}.zip"
        zip_path = os.path.join(downloads_dir, zip_filename)

        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for cid, (folder_name, indices) in clusters_data.items():
                    for i, idx in enumerate(indices):
                        try:
                            # Get original file path
                            if idx < len(self.uploaded_file_paths):
                                file_path = self.uploaded_file_paths[idx]
                                filename = os.path.basename(file_path)
                                
                                # Sanitize folder name
                                safe_folder_name = "".join(c for c in folder_name if c.isalnum() or c in (' ', '-', '_')).strip()
                                if not safe_folder_name:
                                    safe_folder_name = f"Cluster_{cid + 1}"
                                
                                # Write original file to zip
                                zip_file.write(file_path, arcname=f"{safe_folder_name}/{filename}")
                        except Exception as e:
                            logging.exception(f"Failed to process image index {idx} in cluster {cid}: {e}")
            
            yield rx.download(
                url=f"/downloads/{zip_filename}",
                filename="grouped_photos.zip",
            )
        except Exception as e:
            logging.error(f"Error creating zip file: {e}")
            yield rx.toast.error("Error creating download file.")

    @rx.event(background=True)
    async def download_cluster(self, cluster_id: int):
        """Generate and download a ZIP file for a specific cluster using ORIGINAL files."""
        async with self:
            cluster_id = int(cluster_id)
            if cluster_id not in self.cluster_indices:
                yield rx.toast.error("Cluster not found.")
                return
            indices = self.cluster_indices[cluster_id]
            
        # Create downloads directory in assets
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets")
        downloads_dir = os.path.join(assets_dir, "downloads")
        os.makedirs(downloads_dir, exist_ok=True)

        # Generate unique filename
        zip_filename = f"cluster_{cluster_id + 1}_{uuid.uuid4()}.zip"
        zip_path = os.path.join(downloads_dir, zip_filename)

        try:
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for idx in indices:
                    try:
                        if idx < len(self.uploaded_file_paths):
                            file_path = self.uploaded_file_paths[idx]
                            filename = os.path.basename(file_path)
                            zip_file.write(file_path, arcname=filename)
                    except Exception as e:
                        logging.exception(f"Failed to process image index {idx} for zipping: {e}")
            
            yield rx.download(
                url=f"/downloads/{zip_filename}",
                filename=f"cluster_{cluster_id + 1}.zip",
            )
        except Exception as e:
            logging.error(f"Error creating zip file: {e}")
            yield rx.toast.error("Error creating download file.")

    @rx.event(background=True)
    async def start_clustering(self):
        """Run the backend clustering pipeline."""
        async with self:
            if not self.can_cluster:
                return
            self.processing = True
            self.clustering_progress = 0
            self.cluster_results = []
            self.clusters = {}
            self.status_message = "Preparing images..."

        # Use the persistent upload directory
        images_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploaded_files")
        
        # Use backend output directory
        output_dir = backend_config.OUTPUT_DIR if os.path.isabs(backend_config.OUTPUT_DIR) else os.path.abspath(os.path.join(BACKEND_PATH, backend_config.OUTPUT_DIR))
        os.makedirs(output_dir, exist_ok=True)

        try:
            async with self:
                self.clustering_progress = 10
                self.status_message = "Loading and validating..."
                yield

            # Configure pipeline
            backend_config.OUTPUT_DIR = output_dir
            backend_config.VERBOSE = False 
            
            pipeline = PhotoClusteringPipeline(backend_config)
            
            # 1. Load
            pipeline.load_images(images_dir)
            
            async with self:
                self.clustering_progress = 30
                self.status_message = "Analyzing images..."
                yield
            
            # 2. Embeddings (Run in thread to allow progress updates)
            import threading
            import time
            
            embedding_thread = threading.Thread(target=pipeline.generate_embeddings)
            embedding_thread.start()
            
            while embedding_thread.is_alive():
                async with self:
                    # Map pipeline progress (0-100) to UI progress (10-80)
                    # Embeddings take the most time, so give it more space
                    ui_progress = 10 + int(pipeline.current_progress * 0.7)
                    self.clustering_progress = ui_progress
                    
                    if pipeline.current_eta > 0:
                        self.status_message = f"Analyzing images... {int(pipeline.current_progress)}% - ETA: {pipeline.current_eta:.0f}s"
                    else:
                        self.status_message = f"Analyzing images... {int(pipeline.current_progress)}%"
                yield
                await asyncio.sleep(0.5)
            
            embedding_thread.join()
            
            async with self:
                self.clustering_progress = 80
                self.status_message = "Detecting groups and patterns..."
                yield
                # Give UI a moment to update
                await asyncio.sleep(0.1)
                
            # 3. Cluster
            # Run in thread to avoid blocking if it takes time
            cluster_thread = threading.Thread(target=pipeline.cluster_images)
            cluster_thread.start()
            
            while cluster_thread.is_alive():
                 await asyncio.sleep(0.2)
            
            cluster_thread.join()
            
            async with self:
                self.clustering_progress = 90
                self.status_message = "Organizing results..."
                yield
                
            # 4. Save
            results_path = pipeline.save_results(output_dir)

            # Read results
            with open(results_path, 'r') as f:
                results = json.load(f)
            
            # Parse clusters
            new_clusters = {}
            new_cluster_indices = {}
            cluster_results_list = [-1] * len(self.image_previews)
            new_cluster_names = {}
            
            # Create a map of filename -> index for quick lookup
            filename_to_index = {os.path.basename(p): i for i, p in enumerate(self.uploaded_file_paths)}

            for cluster_data in results['clusters']:
                cluster_id = cluster_data['cluster_id']
                paths = cluster_data['images']
                
                if cluster_id == -1:
                    continue # Skip noise
                
                if cluster_id not in new_clusters:
                    new_clusters[cluster_id] = []
                    new_cluster_indices[cluster_id] = []
                    new_cluster_names[cluster_id] = f"Cluster {cluster_id + 1}"
                
                for p in paths:
                    filename = os.path.basename(p)
                    if filename in filename_to_index:
                        idx = filename_to_index[filename]
                        new_clusters[cluster_id].append(self.image_previews[idx])
                        new_cluster_indices[cluster_id].append(idx)
                        cluster_results_list[idx] = cluster_id
            
            # Filter out empty clusters
            final_clusters = {k: v for k, v in new_clusters.items() if len(v) > 0}
            final_cluster_indices = {k: v for k, v in new_cluster_indices.items() if k in final_clusters}
            final_cluster_names = {k: v for k, v in new_cluster_names.items() if k in final_clusters}
            
            async with self:
                self.clusters = final_clusters
                self.cluster_indices = final_cluster_indices
                self.cluster_results = cluster_results_list
                self.cluster_names = final_cluster_names
                self.processing = False
                self.clustering_progress = 100
                self.status_message = "Completed!"
            
            yield rx.redirect("/results")

        except Exception as e:
            logging.exception(f"Pipeline failed: {e}")
            async with self:
                self.processing = False
                self.status_message = "Error in the process"
            yield rx.toast.error(f"Clustering failed: {str(e)}")