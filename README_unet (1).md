# Brain Tumor Segmentation using U-Net

Implementation of brain tumor segmentation using U-Net architecture in TensorFlow 2.x.

---

## Architecture

| ![U-Net Architecture](img/u-net-architecture.png) |
| :--: |
| *U-Net Architecture* |

U-Net consists of an encoder (downsampling) and decoder (upsampling) path with skip connections.

| Layer | Filters |
|-------|---------|
| Encoder Block 1 | 64 |
| Encoder Block 2 | 128 |
| Encoder Block 3 | 256 |
| Encoder Block 4 | 512 |
| Bottleneck | 1024 |
| Decoder Block 1 | 512 |
| Decoder Block 2 | 256 |
| Decoder Block 3 | 128 |
| Decoder Block 4 | 64 |
| Output | 1 (sigmoid) |

---

## Files

| File | Description |
|------|-------------|
| `unet.py` | U-Net model architecture |
| `train.py` | Training script |
| `test.py` | Testing and evaluation script |
| `metrics.py` | Dice coefficient and Dice loss |

---

## Dataset

Brain Tumor MRI Dataset from Kaggle:  
🔗 https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Structure:
```
data/
├── images/   ← MRI images (.png)
└── masks/    ← Ground truth masks (.png)
```

---

## Requirements

```
tensorflow >= 2.0
opencv-python
numpy
scikit-learn
pandas
tqdm
```

Install:
```bash
pip install tensorflow opencv-python numpy scikit-learn pandas tqdm
```

---

## How to Run

### Step 1 — Train
```bash
python train.py
```
- Image size: 256×256
- Batch size: 16
- Epochs: 500 (with early stopping)
- Optimizer: Adam (lr=1e-4)
- Loss: Dice Loss
- Saves model to `files/model.h5`

### Step 2 — Test
```bash
python test.py
```
- Loads model from `files/model.h5`
- Saves predictions to `results/`
- Prints F1, Jaccard, Recall, Precision

---

## Results

Each output image contains (left to right):
1. Input MRI image
2. Ground truth mask
3. Predicted mask

| ![](results/3.png) |
| :--: |
| ![](results/6.png) |
| ![](results/12.png) |
| ![](results/16.png) |
| ![](results/26.png) |
| ![](results/29.png) |
| ![](results/33.png) |
| ![](results/35.png) |
| ![](results/55.png) |
| ![](results/69.png) |
| ![](results/86.png) |

---

## Metrics

| Metric | Description |
|--------|-------------|
| F1 / Dice | Overlap between prediction and ground truth |
| Jaccard (IoU) | Intersection over Union |
| Recall | Sensitivity — tumor pixels correctly detected |
| Precision | How accurate the predictions are |

