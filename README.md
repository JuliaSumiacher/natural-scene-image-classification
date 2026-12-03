# natural-scene-image-classification

Classification of natural scene images into six categories with TensorFlow/Keras, comparing a dense network, a convolutional network, a custom residual network (ResNet-style) and transfer learning with EfficientNetB0.

## Dataset

About 24,000 RGB images of 150×150 pixels of natural scenes from around the world (the Intel Image Classification dataset), split into six classes:

🏢 buildings · 🌲 forest · 🧊 glacier · ⛰️ mountain · 🌊 sea · 🛣️ street

| Split | Images | Use |
| --- | --- | --- |
| Train | ~14,000 | Training (80%) and validation (20%) |
| Test | ~3,000 | Final evaluation |
| Prediction | ~7,000 | Unlabeled images for qualitative predictions |

The notebook downloads the dataset automatically from Google Drive with `gdown`.

## Notebook contents

`natural_scene_image_classification.ipynb` covers:

1. **Exploratory data analysis**: sample images per class, image format check, class balance (2,191–2,512 training images per class, so the dataset is roughly balanced) and RGB color distribution per class.
2. **Data pipeline**: `image_dataset_from_directory` with batches of 64, one-hot labels and in-model data augmentation (random flips, translation and contrast).
3. **Models**:
   - **Dense network**: `Flatten → 256 → 128 → 64 → 6`.
   - **Convolutional network**: four `Conv2D` layers (8–64 filters) with max pooling, dropout and a dense head.
   - **Residual network**: residual blocks with batch normalization and projection shortcuts.
   - **Transfer learning**: a frozen EfficientNetB0 backbone pretrained on ImageNet with global average pooling and a small dense head.
4. **Training**: Adam, categorical cross-entropy, early stopping on the validation loss and checkpointing of the best model.
5. **Evaluation**: accuracy and loss curves, test metrics, classification report, confusion matrix and predictions on unseen images for every model.

## Results

| Model | Epochs | Test accuracy | Test loss |
| --- | --- | --- | --- |
| Dense | 80 | 0.567 | 1.134 |
| Convolutional | 40 | 0.847 | 0.443 |
| Residual (ResNet) | 35 | 0.850 | 0.439 |
| **Transfer learning (EfficientNetB0)** | 21 | **0.919** | **0.218** |

F1-score per class:

| Model | buildings | forest | glacier | mountain | sea | street |
| --- | --- | --- | --- | --- | --- | --- |
| Dense | 0.37 | 0.74 | 0.60 | 0.57 | 0.36 | 0.62 |
| Convolutional | 0.80 | 0.96 | 0.81 | 0.80 | 0.86 | 0.85 |
| Residual (ResNet) | 0.85 | 0.92 | 0.80 | 0.81 | 0.86 | 0.86 |
| Transfer learning | 0.91 | 1.00 | 0.86 | 0.88 | 0.96 | 0.93 |

Key takeaways:

- The dense network cannot capture spatial features and performs worst.
- The convolutional and residual networks perform similarly; the residual network is probably too shallow to benefit from its skip connections.
- Transfer learning is the most accurate and consistent model, thanks to features learned on ImageNet.
- The most frequent confusions are *glacier* vs. *mountain* and *buildings* vs. *street*, which are visually similar.

## Getting started

The notebook is designed for **Google Colab** with a GPU runtime: open it in Colab, select *Runtime → Change runtime type → GPU* and run all cells.

To run it locally (a GPU is strongly recommended):

```bash
git clone https://github.com/<your-username>/natural-scene-image-classification.git
cd natural-scene-image-classification

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook natural_scene_image_classification.ipynb
```

The dataset download cell uses shell commands (`!mkdir`, `!gdown`, `!unzip`) that work in Colab and on Linux/macOS.

## Authors

- Julia Sumiacher
- Nancy Lucía Cima
- Gonzalo Longo
