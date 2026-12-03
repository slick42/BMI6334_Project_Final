# Predicting Alzheimer's progression from longitudinal MRI (BMI 6334)

Code for a course project using ADNI / TADPOLE data. **No ADNI data, subject
identifiers, manifests, slices, volumes, checkpoints or predictions are included**
(ADNI data-use agreement). You need your own ADNI access to reproduce the results.

## Question
Can a deep model read brain MRI to predict which subjects will worsen, and does it add
anything beyond the clinical record?
- **Task A:** scan-pair progression (does the diagnosis worsen between two consecutive scans?), scored by AUROC.
- **Task B:** TADPOLE forecast on D4 (diagnosis, ADAS-Cog13, ventricles), scored with the challenge metrics.

## Method
1. T1 scans are affine-registered to MNI152 (80x48x96, 1 mm); four coronal slices are cut at MNI y = -36, -28, -20, -12 mm.
2. **Step 1, anatomy:** a Siamese ResNet18 (layers 3-4 trained) predicts FreeSurfer volumes and ADAS-Cog13 change. No progression label is used.
3. **Head A:** a small head on frozen features of the previous and current scan.
   **Head B:** a GRU over frozen features of the whole scan history plus time gaps (two seeds averaged). Heads A and B are separate.
4. Forecasting uses gradient boosting on clinical history, with and without the image score.

## Layout
- `pipeline/` preprocessing steps 01-07 (conversion, registration, manifests)
- `extract_slices_registered.py` slice extraction from registered volumes
- `train_paired_cnn.py`, `predict_cnn.py` image model (stage 1 / stage 2) and inference
- `train_sequence_head.py` sequence heads
- `image_only_eval.py` cross-validation ladder, paired differences, D4 pair evaluation
- `tadpole_data.py`, `tadpole_metrics.py`, `forecast_baselines.py` TADPOLE forecasting and official metrics

## Setup
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # install a torch build matching your GPU (CUDA or ROCm)
```
Set the paths at the top of the notebook to your local ADNI files, then run it or the scripts in the notebook's order.

## Acknowledgement
Data used in preparation of this work were obtained from the Alzheimer's Disease Neuroimaging
Initiative (ADNI) database (adni.loni.usc.edu). The ADNI investigators contributed to the design
and implementation of ADNI and provided data but did not participate in analysis or writing of this work.
