# Traffic Sign Recognition | Classical ML vs MobileNetV2

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A comparative computer vision notebook using German Traffic Sign Recognition Benchmark (GTSRB) images to explore hand-engineered dimensionality reduction and transfer learning.

## Architecture

```mermaid
flowchart TD
 A[GTSRB RGB images] --> B[Resize and normalize]
 B --> C[Flatten sampled images]
 C --> D[PCA: retain 95% variance]
 D --> E[KNN / GaussianNB / Random Forest]
 B --> F[ImageNet-pretrained MobileNetV2]
 F --> G[Traffic sign classifier]
```

## Recorded notebook results

| Approach | Accuracy |
|---|---:|
| KNN | 50.39% |
| Gaussian Naive Bayes | 41.89% |
| Random Forest | 72.75% |
| MobileNetV2 | **94.10%** |

The classical approaches use a subset of batches and a separate split; the MobileNetV2 pipeline uses its own test loader. The comparison is therefore exploratory rather than a controlled benchmark.

## Technical focus

Custom PyTorch Dataset/DataLoader, 256×256 RGB images, PCA, transfer learning, model evaluation, and single-image inference.

## Reproduce the experiment

1. Clone this repository and open [`traffic-sign-classifier.ipynb`](traffic-sign-classifier.ipynb) in Jupyter or a hosted notebook environment.
2. Install the dependencies (prefer a fresh virtual environment):

   ```bash
   pip install numpy pandas opencv-python matplotlib seaborn scikit-learn torch torchvision Pillow jupyter
   ```
3. Attach the [GTSRB Kaggle dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and adjust data paths, including the optional inference image.
4. Run the notebook from top to bottom.

## Interpretation and limitations

PCA is fitted before the classical train/test split, so its reported results may be optimistic; fit it inside a pipeline for future comparisons. The notebook is not validated for safety-critical driving. See the bundled `LICENSE`.
