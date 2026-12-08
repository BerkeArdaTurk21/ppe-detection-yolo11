# Construction PPE Detection with a Fine-Tuned YOLO11n

Lab Assignment 2 — *Development and cloud deployment of an object detection application using pretrained YOLO* (Deep Learning Lab, Vizja University).

A YOLO11n model pretrained on COCO is fine-tuned on the Ultralytics **Construction-PPE** dataset to detect personal protective equipment (and missing equipment) on construction sites. A Streamlit web app serves the fine-tuned `best.pt`.

- **Live app:** _added after deployment_
- **Notebook (with outputs):** [`notebooks/Lab8_PPE_YOLO11.ipynb`](notebooks/Lab8_PPE_YOLO11.ipynb) · [open in Colab](https://colab.research.google.com/github/BerkeArdaTurk21/ppe-detection-yolo11/blob/main/notebooks/Lab8_PPE_YOLO11.ipynb)

## Results

Fine-tuned `best.pt` on the **held-out test set** (100 images, 1,487 boxes, never used for training or model selection):

| Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 | Inference (GPU / CPU) |
|---|---|---|---|---|---|
| **0.877** | **0.717** | **0.789** | **0.770** | **0.558** | 29 ms / 56 ms per image |

Validation split (used to pick `best.pt`): mAP@0.5 0.748, mAP@0.5:0.95 0.531. These are close to the test scores, so there is no sign of overfitting to the selection data.

**Pretrained vs fine-tuned on the same 100 test images**

| | Pretrained YOLO11n (COCO) | Fine-tuned `best.pt` |
|---|---|---|
| Person mAP@0.5 / mAP@0.5:0.95 | 0.942 / 0.751 | 0.957 / 0.823 |
| All 12 classes, mean mAP@0.5 | 0.079 | **0.773** |
| All 12 classes, mean F1 | 0.077 | **0.784** |

The pretrained model only knows `person` from the 12 PPE classes, so it cannot detect helmets, vests or missing equipment. Fine-tuning replaces its 80-class head with a 12-class head.

**Per class (test, mAP@0.5):** goggles 0.99 · Person 0.96 · vest 0.90 · forklift 0.90 · gloves 0.84 · helmet 0.81 · no_boots 0.77 · no_vest 0.75 · boots 0.75 · no_gloves 0.68 · no_helmet 0.54 · no_goggle 0.34.

The weakest classes are rare, small, and defined by a missing item: `no_goggle` and `no_helmet`. The best validation score came at the last epoch, so longer training would probably help.

**Training:** 30 epochs, 640 px, batch 16, seed 42, from `yolo11n.pt`. Training took 5.3 minutes on an NVIDIA RTX 4060 Laptop GPU (Ultralytics 8.4.230, PyTorch 2.11 + CUDA 12.8). No Colab T4 was available at the time; the notebook runs unchanged on Colab.

| Training curves | Ground truth vs pretrained vs fine-tuned |
|---|---|
| ![training curves](results/training_curves.png) | ![comparison](results/comparison_pretrained_vs_finetuned.jpg) |

More figures and tables are in [`results/`](results): class distribution, ground-truth samples, confusion matrices, PR curves, per-class CSV and `metrics.json`. The full discussion is at the end of the notebook.

## Dataset

**Ultralytics Construction-PPE Dataset**, Ultralytics team, November 2026, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Documentation: <https://docs.ultralytics.com/datasets/detect/construction-ppe/>

- 1,000 images (800 train + 200 val in the downloaded release), 12 classes, YOLO format.
- Classes: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`.
- The release has **no test split**. 100 images (seed 42) were held out from the train split as a test set that is never used for training or model selection. The validation split picks `best.pt`.

## Pretrained model

**YOLO11n** (`yolo11n.pt`) from Ultralytics, pretrained on COCO (80 classes). Docs: <https://docs.ultralytics.com/models/yolo11/> · Code: <https://github.com/ultralytics/ultralytics>. Loading it by name downloads the weights automatically.

## Repository layout

```
├── streamlit_app.py          # Streamlit application (Task 5)
├── requirements.txt          # Python dependencies (CPU PyTorch)
├── packages.txt              # system libraries for OpenCV on Streamlit Cloud
├── models/best.pt            # fine-tuned weights used by the app
├── notebooks/                # notebook with outputs (Tasks 1-4)
├── results/                  # figures, tables and metrics.json from the notebook
├── test_images/              # unseen test images for the demo
└── screenshots/              # screenshots of the deployed app
```

## Run it yourself

**Notebook:** open `notebooks/Lab8_PPE_YOLO11.ipynb` in Google Colab, choose *Runtime → Change runtime type → T4 GPU*, then *Run all* (about 15 minutes). It also runs locally on any CUDA GPU with `pip install ultralytics pyyaml`. The last cell downloads `lab8_outputs.zip` with `best.pt`, `results/` and the demo images.

**App locally:**

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

**Deployment (Streamlit Community Cloud):** *New app* → this repository, branch `main`, main file `streamlit_app.py`. `requirements.txt` installs the CPU build of PyTorch to keep the image small, and `packages.txt` adds the system libraries OpenCV needs.

## Model weights

`models/best.pt` is the fine-tuned YOLO11n checkpoint (about 5 MB), small enough to keep in the repository, so no external model storage is needed. No credentials or API keys are used anywhere in this project.

## Acknowledgements and licences

- Dataset: Ultralytics Construction-PPE, CC BY 4.0.
- Model and training code: [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0. The fine-tuned weights are derived from Ultralytics YOLO11n and fall under the same licence; this repository is public and open source accordingly.
- Libraries: PyTorch, Streamlit, Pillow, pandas, NumPy, Matplotlib.
- Training ran on a local NVIDIA RTX 4060 Laptop GPU.
