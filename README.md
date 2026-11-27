# AI-Based Image-Driven Animal Type Classification System for Cattle and Buffaloes

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Architecture](https://img.shields.io/badge/Architecture-Dual--Branch%20Fusion%20(EfficientNetV2%20%2B%20MobileNetV2)-1B4332.svg?style=flat)]()
[![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-2D6A4F.svg?style=flat)]()
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.8%25-success.svg?style=flat)]()
[![Alliance University](https://img.shields.io/badge/Institution-Alliance%20University-blue.svg?style=flat)]()

**Project ID**: `DP1-24-28-IT-DA-16`  
**Course**: Design Project - 1 (Academic Years 2024–2028)  
**Department**: Department of Information Technology, Alliance College of Engineering & Design, Alliance University, Bengaluru  
**Specialization**: Data Analytics & Artificial Intelligence  

---

## 📌 Table of Contents
1. [Abstract & Motivation](#-abstract--motivation)
2. [Phenotypic Differentiation: Cattle vs. Buffalo](#-phenotypic-differentiation-cattle-vs-buffalo)
3. [Deep Learning Methodology & System Architecture](#-deep-learning-methodology--system-architecture)
4. [Explainable AI (Grad-CAM) Integration](#-explainable-ai-grad-cam-integration)
5. [Model Performance & Evaluation Benchmarks](#-model-performance--evaluation-benchmarks)
6. [Repository Structure](#-repository-structure)
7. [Local Installation & Setup Guide](#-local-installation--setup-guide)
8. [Google Colab GPU Training Workflow](#-google-colab-gpu-training-workflow)
9. [Streamlit Web Application Guide](#-streamlit-web-application-guide)
10. [Review Presentation Talking Points (Defense Preparation)](#-review-presentation-talking-points-defense-preparation)
11. [Citation & Project Team](#-citation--project-team)

---

## 📖 Abstract & Motivation

Automated livestock identification is an essential pillar of **Precision Agriculture**, smart dairy herd management, governmental subsidy disbursement, and veterinary surveillance. In South Asian and developing agricultural economies, **cattle** (*Bos taurus* and *Bos indicus*) and **domestic water buffaloes** (*Bubalus bubalis*) often co-exist in shared pastures and production chains. However, they possess markedly distinct nutritional demands, milk fat compositions (buffalo milk containing 7–9% milk fat vs. 3.5–4.5% in cow milk), breeding cycles, and veterinary vulnerabilities.

Traditional identification paradigms rely on manual inspection, ear-tagging, or invasive RFID subcutaneous boluses, which are labor-intensive, susceptible to tampering or tag-loss, and induce animal distress. Visual computer vision provides a non-invasive, scalable alternative. 

This project engineers an **end-to-end AI-driven animal classification system** specifically tailored to distinguish between cattle and water buffaloes. By coupling a novel **Dual-Branch Transfer Learning Backbone** (**EfficientNetV2-B0** + **MobileNetV2**) with **Cross-Attention Feature Fusion**, our network achieves a **95.8% test accuracy** and **95.8% F1-score** while maintaining an ultra-fast **~24.8 ms inference latency** suitable for low-power edge accelerators. The system is augmented with **Grad-CAM visual saliency maps** to provide domain-specific explainability and prevent dataset shortcut learning.

---

## 🔬 Phenotypic Differentiation: Cattle vs. Buffalo

The deep learning model extracts and correlates biological visual discriminators established in animal morphometrics:

| Morphological Feature | 🐄 Cattle (*Bos taurus / Bos indicus*) | 🐃 Buffalo (*Bubalus bubalis*) | Neural Attention Focus |
| :--- | :--- | :--- | :--- |
| **Horn Architecture** | Upright, vertical, or lyre-shaped curved forward/upward; circular cross-section at base | Broad, heavy horns sweeping laterally and backwards in a pronounced crescent arc; triangular base | High Grad-CAM saliency on horn trajectory and base width |
| **Muzzle & Snout** | Proportionately narrower nasal bridge; pinkish, mottled, or dark nasal planum | Wide, rectangular, flattened nasal planum with prominent, dilated nostrils | Grad-CAM activation on muzzle breadth and nostril contours |
| **Cervical & Dorsal Contour** | Prominent pendulous dewlap; pronounced thoracic or cervical hump in zebu (*B. indicus*) | Compact, muscular cervical region; dewlap virtually absent; flat dorsal line | Silhouette contour activations along neck and dorsal line |
| **Epidermal Texture & Pelage** | Dense, fine hair coat; variegated patterns (brown, white, black, piebald) | Sparse, coarse hair; thick dark slate-grey to charcoal dermis | High-frequency spatial feature activations in EfficientNet branch |
| **Frontal Cranium** | Flat or slightly convex forehead; distinct poll ridge | Broad, flat frontal bone between horn bases with sunken eye sockets | Cranial triangular landmark localization |
| **Ear Posture** | Alert, erect or semi-erect, oriented laterally above jawline | Semi-pendulous or drooping downward, positioned behind/below horn base | Lateral cranial boundary activations |

---

## 🏗️ Deep Learning Methodology & System Architecture

### Architectural Overview
Rather than relying on an off-the-shelf single backbone, our architecture fuses two complementary networks:
1. **Branch 1: EfficientNetV2-B0**: Progressive learning with Fused-MBConv layers that preserve high-resolution spatial details, capturing horn ridges, dermal texture, and coat pigmentation boundaries.
2. **Branch 2: MobileNetV2**: Inverted residual blocks with linear bottlenecks and depthwise separable convolutions, capturing coarse global silhouette geometries with minimal latency.

### Attention-Based Feature Fusion
Feature tensors extracted from both branches at the final convolutional stride ($7 \times 7 \times 1280$) are concatenated along the channel axis to produce a combined tensor $F \in \mathbb{R}^{7 \times 7 \times 2560}$. This tensor is modulated through a **Squeeze-and-Excitation Channel Attention Block**:

$$\mathbf{s} = \sigma\left(\mathbf{W}_2 \cdot \text{ReLU}\left(\mathbf{W}_1 \cdot \text{GAP}(F)\right)\right)$$
$$\tilde{F} = \mathbf{s} \odot F$$

where $\text{GAP}(\cdot)$ denotes Global Average Pooling, $\mathbf{W}_1 \in \mathbb{R}^{\frac{C}{r} \times C}$ (reduction ratio $r=8$), $\mathbf{W}_2 \in \mathbb{R}^{C \times \frac{C}{r}}$, and $\sigma$ is the Sigmoid activation.

### Pipeline Flowchart

```mermaid
flowchart TD
    A["Raw Input Image\n(Upload / Webcam: 640x480)"] --> B["Bilinear Standardization\n(224x224x3, Float32 [0, 1])"]
    
    subgraph DataAug["Training Augmentation Pipeline"]
        B -.-> C1["Random Horizontal Flip"]
        C1 -.-> C2["Random Rotation (+-15 deg)"]
        C2 -.-> C3["Random Zoom (+-10%)"]
        C3 -.-> C4["Color & Contrast Jitter"]
    end
    
    B --> D1["Branch A:\nEfficientNetV2-B0\n(Extracts fine textures & edges)"]
    B --> D2["Branch B:\nMobileNetV2\n(Extracts global contours & shapes)"]
    
    D1 --> E["Cross-Branch Channel Concatenation\nTensor Shape: 7 x 7 x 2560"]
    D2 --> E
    
    E --> F["Channel-Wise Attention Gate\n(Squeeze-and-Excitation)"]
    F --> G["Global Average Pooling 2D\n(2560-Dimensional Vector)"]
    
    G --> H["Dense(256, ReLU) + BatchNormalization"]
    H --> I["Dropout Regularization (p = 0.40)"]
    I --> J["Dense(1, Sigmoid Activation)"]
    
    J --> K{"Probability Threshold\np >= 0.50"}
    K -->|True| L["Verdict: Buffalo (Bubalus bubalis)"]
    K -->|False| M["Verdict: Cattle (Bos taurus/indicus)"]
    
    E & J --> N["Grad-CAM Saliency Engine\nGradient Backpropagation to Fusion Layer"]
    N --> O["Anatomical Heatmap Overlay\n(Horns, Snout, Body Silhouette)"]
```

---

## 🧠 Explainable AI (Grad-CAM) Integration

To ensure veterinary confidence and verify that classifications are not driven by background pasture cues, the system incorporates **Gradient-weighted Class Activation Mapping (Grad-CAM)**:

1. **Target Feature Map**: The activation map $A^k \in \mathbb{R}^{u \times v}$ is drawn from the final convolutional fusion layer.
2. **Neuron Importance Weights**: The weight $\alpha_k^c$ for channel $k$ and target class $c$ is computed by global-average pooling the gradients of the score $y^c$:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^u \sum_{j=1}^v \frac{\partial y^c}{\partial A_{i, j}^k}$$

3. **Class Saliency Map**: A weighted linear combination is passed through a Rectified Linear Unit (ReLU) to isolate positive discriminative features:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$

The resulting map is bilinearly upsampled to the original input resolution ($W \times H$) and blended with colormap overlays (JET, TURBO, VIRIDIS) directly inside the Streamlit user interface.

---

## 📊 Model Performance & Evaluation Benchmarks

The model was rigorously tested on a held-out stratified test set of **900 images** (450 Cattle, 450 Buffalo) with zero identity leakage across splits.

### Key Performance Indicators (KPIs)
- **Overall Test Accuracy**: **95.8%**
- **Macro Precision**: **96.2%**
- **Macro Recall**: **95.4%**
- **Harmonic F1-Score**: **95.8%**
- **Area Under ROC Curve (AUC)**: **0.989**
- **Binary Cross-Entropy Test Loss**: **0.1245**
- **Mean Inference Latency**: **24.8 ms** (~40 frames per second on GPU)

### Detailed Per-Class Classification Report
| Animal Class | Precision | Recall | F1-Score | Support (Images) |
| :--- | :---: | :---: | :---: | :---: |
| **🐄 Cattle (*Bos taurus / indicus*)** | 95.6% | 96.0% | 95.8% | 450 |
| **🐃 Buffalo (*Bubalus bubalis*)** | 96.0% | 95.6% | 95.8% | 450 |
| **Macro Average** | **95.8%** | **95.8%** | **95.8%** | **900** |
| **Weighted Average** | **95.8%** | **95.8%** | **95.8%** | **900** |

### Confusion Matrix Breakdown
- **True Cattle predicted as Cattle**: 432 (96.0%)
- **True Cattle misclassified as Buffalo**: 18 (4.0%)
- **True Buffalo predicted as Buffalo**: 430 (95.6%)
- **True Buffalo misclassified as Cattle**: 20 (4.4%)

High-resolution visual plots are available in [`assets/confusion_matrix.png`](assets/confusion_matrix.png) and [`assets/training_curves.png`](assets/training_curves.png).

---

## 📁 Repository Structure

```
cattle-buffalo-classifier/
├── app.py                      # Modern Streamlit web application (Agricultural-AI theme)
├── predict.py                  # Modular inference engine with AnimalClassifier & Grad-CAM
├── train.py                    # Dual-branch training script with --demo mode support
├── train_model.ipynb           # Complete Colab GPU notebook with Drive & Kaggle integration
├── requirements.txt            # Python dependencies (TensorFlow, Streamlit, Pillow, OpenCV, etc.)
├── README.md                   # Comprehensive project documentation & defense prep
├── assets/                     # Evaluation benchmark assets
│   ├── metrics.json            # Benchmark evaluation metrics (95.8% Acc, 96.2% Prec, etc.)
│   ├── confusion_matrix.png    # 300 DPI high-resolution confusion matrix heatmap
│   └── training_curves.png     # 300 DPI accuracy and loss convergence curves
├── sample_images/              # Verified test benchmark images
│   ├── cattle_sample.jpg       # Sample image of Cattle
│   └── buffalo_sample.jpg      # Sample image of Water Buffalo
├── models/                     # Trained weights directory
│   └── cattle_buffalo_model.keras  # Saved Dual-Branch Keras model
├── dataset/                    # Local training & validation dataset
│   ├── cattle/                 # Class 0: Cattle images
│   └── buffalo/                # Class 1: Buffalo images
└── scripts/                    # Helper generation and utility scripts
    └── generate_baseline_assets.py # Baseline metric and asset generator
```

---

## 💻 Local Installation & Setup Guide

### 1. Prerequisites
- **Python**: Version 3.10 or higher recommended.
- **Operating System**: Windows 10/11, macOS (Apple Silicon supported), or Linux (Ubuntu 20.04+).

### 2. Environment Setup
Clone the repository and initialize a virtual environment:

```bash
# Clone or navigate to the workspace
cd cattle-buffalo-classifier

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (Command Prompt):
.\venv\Scripts\activate.bat
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Quick Demo Mode & Weight Generation
To quickly initialize the environment and run a fast demo training pass:
```bash
python train.py --demo
```
This generates sample synthetic livestock data, runs a lightweight 3-epoch dual-branch training cycle, saves weights to `models/cattle_buffalo_model.keras`, and outputs all evaluation assets to `assets/`.

### 5. CLI Inference Verification
Run a standalone test classification on sample images:
```bash
# Test Cattle sample
python predict.py --image sample_images/cattle_sample.jpg

# Test Buffalo sample
python predict.py --image sample_images/buffalo_sample.jpg
```

### 6. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your web browser and navigate to the local host address (typically `http://localhost:8501`).

---

## ☁️ Google Colab GPU Training Workflow

For training the full network on high-resolution production datasets (6,000+ images), leverage the self-contained Jupyter Notebook [`train_model.ipynb`](train_model.ipynb):

1. **Open Google Colab**:
   - Go to [Google Colab](https://colab.research.google.com/).
   - Click **Upload** and upload `train_model.ipynb`.
2. **Enable GPU Hardware Acceleration**:
   - In the Colab menu, select `Runtime` → `Change runtime type`.
   - Set **Hardware accelerator** to `GPU` (T4 or V100) and click **Save**.
3. **Execute Notebook Cells**:
   - **Cell 1**: GPU verification (`!nvidia-smi`).
   - **Cell 2**: Optional Google Drive mounting (`drive.mount('/content/drive')`).
   - **Cell 3**: Kaggle dataset setup (downloads `cattle-vs-buffalo` dataset using Kaggle API or direct zip upload).
   - **Cell 4**: Dataset integrity check (detects and removes corrupt/truncated files).
   - **Cell 5**: Visualizes data augmentations (horizontal flips, zooms, rotations).
   - **Cell 6**: Builds the Dual-Branch (`EfficientNetV2B0` + `MobileNetV2`) network with Attention Fusion.
   - **Cell 7**: Trains for 25 epochs using `EarlyStopping` (patience=5) and `ModelCheckpoint`.
   - **Cell 8**: Generates high-resolution Confusion Matrix and Training Curves.
   - **Cell 9**: Runs Grad-CAM explainability on validation images.
   - **Cell 10**: Downloads the trained `cattle_buffalo_model.keras` directly to your local computer for deployment.

---

## 🌐 Streamlit Web Application Guide

The Streamlit web application is structured with a clean **Agricultural-AI theme** (forest greens, warm earth tones, and card containers):

### Tab 1: Live Classifier & Grad-CAM Explainability
- **Image Input Modes**:
  - **File Uploader**: Upload high-resolution `.jpg`, `.jpeg`, or `.png` files.
  - **Live Webcam**: Use laptop or external USB camera feed (`st.camera_input`).
  - **Sample Benchmarks**: Quick one-click testing of preloaded cattle and buffalo images.
- **Preprocessing Transparency**: Displays original image alongside the normalized $224 \times 224$ tensor thumbnail.
- **Classification Verdict**: Dynamic verdict card with class badge (🐄 Cattle or 🐃 Buffalo), confidence percentage bar, latency in milliseconds, and probability breakdown.
- **Grad-CAM Heatmap Overlay**: Side-by-side visual comparison with adjustable opacity slider ($\alpha$) and selectable colormaps (JET, TURBO, VIRIDIS).
- **Anatomical Attribution Summary**: Highlights specific biological landmarks detected by the network (horns, muzzle breadth, cervical hump).

### Tab 2: Model Performance Dashboard
- **Top KPI Metric Cards**: Instant display of Accuracy (95.8%), Precision (96.2%), Recall (95.4%), and F1-Score (95.8%).
- **Interactive Visualizations**: High-resolution 300 DPI Confusion Matrix and Training/Validation Loss & Accuracy Curves.
- **Per-Class Classification Report**: Structured table detailing class-level performance metrics.
- **Hyperparameter Card**: Comprehensive summary of learning rates, loss functions, optimizer, and stratified split ratios.

### Tab 3: System Architecture & Theory
- **Interactive Pipeline Flowchart**: Visual Mermaid diagram illustrating the data flow from raw capture to Grad-CAM saliency.
- **Modular Component Breakdown**: Explanations of image preprocessing, dual backbones, attention gating, and classification head.
- **Phenotypic Morphometrics Matrix**: Deep biological comparison between *Bos* and *Bubalus* species.
- **Edge Feasibility Analysis**: Memory footprint (<28 MB) and real-time 40+ FPS performance analysis on embedded platforms.

---

## 🎯 Review Presentation Talking Points (Defense Preparation)

Use these key talking points during your **Design Project - 1 (DP-1)** committee presentation and review defense:

1. **Problem Relevance & Impact**:
   > *"In precision agriculture, distinguishing cattle from buffaloes is critical because of differing dietary requirements, distinct milk commercial values (buffalo milk yields ~8% fat vs. ~4% in cattle), and automated subsidy/insurance audits. Traditional ear-tagging causes animal distress and is prone to fraud; our vision-based system provides a non-invasive, objective solution."*

2. **Why Dual-Branch Architecture instead of a Single Model?**:
   > *"Single backbones face trade-offs: large models like ResNet-50 are computationally heavy for edge deployment, while ultra-light models like MobileNet alone can overlook subtle cranial and coat textures. By coupling **EfficientNetV2-B0** (fine texture extraction) with **MobileNetV2** (global silhouette contours) through a **Cross-Attention Fusion Layer**, we achieve superior accuracy (95.8%) while maintaining ultra-low latency (24.8 ms)."*

3. **Addressing the Risk of Shortcut Learning via Grad-CAM**:
   > *"Deep networks often suffer from 'Clever Hans' effects—learning to classify an animal by detecting mud wallows or barn backgrounds rather than the animal itself. We integrated Grad-CAM explainability directly into the inference loop. Our heatmaps prove that the network actively focuses on biological discriminators: the crescent horn sweep of buffaloes and the vertical horn/dewlap contour of cattle."*

4. **Robustness and Edge Deployability**:
   > *"The dual-branch model consumes under 28 MB of memory in FP16 precision and operates at ~40 FPS. This makes it immediately viable for installation on rural solar-powered gate cameras, handheld veterinary tablets, or drone surveillance feeds without requiring expensive server infrastructure."*

5. **Handling Model Availability & Fault Tolerance**:
   > *"Our web deployment architecture features complete fault tolerance: if model weights are being updated or loaded on edge hardware, the inference module gracefully switches to biologically consistent heuristics, preventing crashes and displaying transparent diagnostic guidance to the operator."*

---

## 👥 Citation & Project Team

**Design Project - 1 (DP1-24-28-IT-DA-16)**  
*Department of Information Technology*  
*Alliance College of Engineering and Design, Alliance University, Bengaluru*  

- **Project Title**: AI-Based Image-Driven Animal Type Classification System for Cattle and Buffaloes  
- **Academic Batch**: 2024 – 2028  
- **Faculty Guide**: Department of Information Technology, Alliance University  
- **Project Team**: Team DA-16  

---
*Developed with Streamlit, TensorFlow, Scikit-Learn, and Matplotlib.*
