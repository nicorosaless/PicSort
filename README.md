# 📸 PicSort - Intelligent Image Clustering Tool

PicSort is an automatic clustering system designed to organize large collections of images using AI. It uses deep learning (ResNet50 + HDBSCAN) to group similar images without manual labeling, featuring a modern web interface built with Reflex.

## 🎥 Demo

Check out the live demo on YouTube: [PicSort Demo](https://www.youtube.com/watch?v=LCyMbxa6Ge4)

## 📋 Project Overview

PicSort automatically clusters images based on visual similarity:
1. Extracts features using a pre-trained ResNet50 neural network
2. Groups images into clusters using HDBSCAN algorithm
3. Provides an intuitive web interface for uploading and organizing images
4. Generates organized results with metadata and visualizations

## 🚀 How It Works

The system processes any collection of images through these steps:
1. **Feature Extraction:** Images are passed through ResNet50 to create numerical embeddings
2. **Dimensionality Reduction:** Optional PCA to optimize clustering performance
3. **Clustering:** HDBSCAN automatically detects groups of similar images
4. **Results:** JSON output with cluster assignments and metadata

## 🌐 Web Interface

The project features a modern web application built with Reflex:

### Reflex Frontend
* **Directory:** `frontend/`
* **Description:** Interactive web app for uploading images and viewing clustering results
* **Features:** Drag-and-drop upload, real-time clustering, cluster visualization
* **Run:** `cd frontend && reflex run`

### Streamlit App (Alternative)
* **File:** `streamlit_app.py`
* **Description:** Simple web interface using Streamlit
* **Run:** `streamlit run streamlit_app.py`

## 🚀 Execution Order and File Description

To run the project, follow this order. Make sure to install dependencies (`pip install -r backend/requirements.txt`).

### 1. Configuration (Optional)
* **File:** `backend/config.py`
* **Description:** Defines global parameters like resize size (`IMAGE_SIZE`), device (CPU/CUDA), and clustering parameters.
* **Note:** Already configured to resize images to 256x256 for fast processing.

### 2. Processing and Clustering (Main Pipeline)
There is no single `main.py` file, but you can execute the pipeline using a Python script or by interacting with the modules. The main logic resides in:

* **File:** `backend/pipeline.py`
    * **What it does:** The "orchestra conductor".
    * **Flow:**
        1. `load_images`: Loads image paths.
        2. `generate_embeddings`: Passes images through ResNet50 to obtain numerical vectors (embeddings).
        3. `cluster_images`: Uses HDBSCAN to group vectors.
        4. `save_results`: Saves `clustering_results.json` and `embeddings.npy`.

* **File:** `backend/processing/image_processor.py`
    * **What it does:** Handles image loading.
    * **Optimization:** Includes intelligent pixel reduction. For large images, uses `img.draft()` or `thumbnail` to load in low resolution before processing, saving memory and time.

* **File:** `backend/clustering/cluster_engine.py`
    * **What it does:** Contains HDBSCAN logic for finding groups in data.

### 3. Utility Scripts
Located in `backend/scripts/`:
* `run_example.sh`: A bash script showing how to execute the full flow step by step (precompute -> cluster -> visualize).
* `precompute_embeddings.py`: Script to generate embeddings only (useful if you have many images and want to save progress).
* `cluster_embeddings.py`: Script to cluster already generated embeddings (allows testing different clustering parameters without re-processing images).
* `viz_clusters.py`: Generates visualizations of found clusters.

## ⚡ Performance Optimization

The pipeline includes critical **pixel reduction** for performance:
- Original images are not processed at full size.
- Dynamically resized to 256x256 pixels during loading.
- This allows the neural network (ResNet50) to process thousands of images in minutes instead of hours, maintaining semantic information needed for proper grouping.

## 🛠️ Quick Usage Example

You can create a small `run.py` script in the root to process your images:

```python
from backend.pipeline import PhotoClusteringPipeline

pipeline = PhotoClusteringPipeline()
pipeline.run(image_folder="your_images", output_dir="backend/output")
```

## 🌐 Web Interfaces

The project includes two web interfaces for easier interaction:

### Streamlit App
* **File:** `streamlit_app.py`
* **Description:** Simple web app using Streamlit for uploading and clustering images.
* **Run:** `streamlit run streamlit_app.py`

### Reflex Frontend
* **Directory:** `frontend/`
* **Description:** Modern web app built with Reflex framework.
* **Run:** `cd frontend && reflex run`

## 📁 Project Structure

```
PicSort/
├── backend/                    # Core clustering backend
│   ├── config.py              # Configuration settings
│   ├── pipeline.py            # Main processing pipeline
│   ├── processing/            # Image processing modules
│   ├── clustering/            # Clustering algorithms
│   ├── data/                  # Dataset storage
│   └── scripts/               # Utility scripts
├── frontend/                  # Reflex web application
├── fotos_boda/               # Sample images
├── streamlit_app.py          # Streamlit web app
├── requirements-streamlit.txt # Streamlit dependencies
└── README.md                 # This file
```

## 🧠 Technical Details

### AI Models Used
- **Feature Extraction:** ResNet50 (pre-trained on ImageNet)
- **Clustering:** HDBSCAN (Hierarchical Density-Based Spatial Clustering)
- **Dimensionality Reduction:** Optional PCA for performance

### Key Optimizations
- Intelligent image resizing for large images
- Batch processing with PyTorch DataLoader
- Memory-efficient embedding storage
- Automatic cluster detection without specifying K

## 📊 Output Format

The system generates:
- `clustering_results.json`: Cluster assignments with metadata
- `embeddings.npy`: Numerical representations of images
- Visualization plots (optional)

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nicorosaless/PicSort.git
   cd PicSort
   ```

2. **Install dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

3. **Run clustering on sample data:**
   ```bash
   python -c "from backend.pipeline import PhotoClusteringPipeline; p = PhotoClusteringPipeline(); p.run('fotos_boda')"
   ```

   Or replace `'fotos_boda'` with your own image folder path.

4. **Launch web interface:**
   ```bash
   # Streamlit
   streamlit run streamlit_app.py

   # Or Reflex
   cd frontend && reflex run
   ```

## 🎯 Use Cases

- **Photographers:** Organize event photos automatically
- **Content Creators:** Group images by themes/scenes
- **Personal Collections:** Find similar images in large albums
- **Dataset Preparation:** Pre-cluster images for ML training
- **Digital Asset Management:** Organize image libraries
- **Research:** Analyze visual patterns in image collections

## 📈 Performance

- **Input:** High-resolution images (up to 24MP)
- **Processing:** ~1-2 seconds per image on modern hardware
- **Memory:** Optimized for large datasets
- **Accuracy:** Semantic clustering based on visual content

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues and pull requests.

## 📄 License

This project is open source. Please check individual files for license information.

## 📞 Contact

For questions or support, please open an issue on GitHub.

---

**Built with ❤️ for anyone working with image collections** 📸✨
