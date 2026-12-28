# Beyond Accuracy: Explainability and Shortcut Learning in Chest X-Ray Classification

A research-oriented PyTorch study of pneumonia classification, distribution shift and model sensitivity to non-pulmonary image regions. Four ResNet18 variants and two lightweight diagnostic controls are compared. **Research/education only; not a clinical tool.**

## Key results

| Model | Test accuracy | Balanced accuracy | ROC-AUC | Macro F1 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 85.90% | 83.93% | 0.9378 | 0.8462 | 56 | 32 |
| Fine-Tuned | 87.50% | 83.42% | **0.9770** | 0.8549 | 77 | 1 |
| Random Border Masking | **90.22%** | **87.39%** | 0.9616 | **0.8902** | 56 | 5 |
| Lung-Guided | 79.65% | 72.95% | 0.9522 | 0.7447 | 126 | 1 |
| Mask-Only logistic regression | 70.35% | 62.09% | 0.7816 | 0.6121 | 166 | 19 |

![Original test ROC and confusion matrices for the first two models](results/figures/original_test_roc_confusion.png)

- Fine-tuning increased validation accuracy from 89.60% to 98.21%, but test accuracy reached only 87.50%.
- Border masking during training improved observed test accuracy by 2.72 percentage points, reducing false positives from 77 to 56 while increasing false negatives from 1 to 5. It did **not** improve border-occlusion sensitivity relative to ordinary fine-tuning (4.64 vs 2.23 percentage points).
- A metadata-only balanced logistic regression achieved 84.03% validation accuracy. A mask-only classifier achieved 90.65% validation accuracy and 0.9729 validation AUC, but only 70.35% test accuracy. These controls demonstrate predictive information without direct access to original image intensities; they do not prove causal shortcut use.
- Grad-CAM (implemented with PyTorch hooks and gradients), LIME, Partition SHAP and equal-area occlusion provided complementary local evidence of peripheral-region dependence in selected errors.

## Explainability and error analysis

### Grad-CAM: class-specific explanations

![Grad-CAM for both classes on a false-negative radiograph](results/figures/gradcam_class_comparison.png)

The same validation radiograph is labeled PNEUMONIA but predicted NORMAL (70.49%). Grad-CAM maps the positive contributions to each class logit using the last residual block. Each map is normalized independently, so spatial patterns, not absolute magnitudes, are comparable.

### LIME and Partition SHAP: a false-positive case

![LIME superpixels and positive pneumonia contributions](results/figures/lime_false_positive.png)

![Partition SHAP positive and negative contributions to pneumonia probability](results/figures/shap_false_positive.png)

Both methods explain a validation radiograph labeled NORMAL but predicted PNEUMONIA. LIME highlights up to five positively weighted superpixels; SHAP shows signed attributions relative to its blur-based masking reference. Several highlighted regions are peripheral. In a separate equal-area occlusion experiment on this same case, masking lateral strips reduced the predicted pneumonia probability from 68.49% to 3.72%. These observations motivate a shortcut-learning hypothesis, but do not establish causal or clinical validity.

## Lung segmentation and failure analysis

![Three examples of PSPNet lung masks and masked radiographs](results/figures/lung_segmentation_examples.png)

The lung-guided classifier receives masked radiographs when the predicted lung coverage is within the predefined heuristic range. Removing peripheral pixels did not improve test performance at the default decision threshold.

<details>
<summary>View the seven low-coverage segmentation failures</summary>

![Seven development images with lung mask coverage below ten percent](results/figures/lung_segmentation_failures.png)

All seven cases were pneumonia-labeled. The pipeline falls back to the original image instead of discarding it or applying a nearly empty mask. Coverage checks do not establish anatomical accuracy, and the mask-only control suggests that geometry and segmentation artifacts can themselves contain predictive information.

</details>

**Figure attribution:** Source radiographs: Daniel Kermany, Kang Zhang and Michael Goldbaum (2018), [Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification, V2](https://doi.org/10.17632/rscbjbr9sj.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed via the [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Figures contain resized radiographs and model-generated overlays, superpixel boundaries or segmentation masks. These are illustrative research outputs, not clinical annotations.

## Data and experimental protocol

Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), based on Kermany et al. Original train: 5,216; original validation: 16 (not used); original test: 624. Conservative filtering removed 457 training radiographs with filename-derived candidate groups overlapping test names. These identifiers are ambiguous and not verified patient IDs. The remaining 4,759 images were split using the first fold of StratifiedGroupKFold (5 folds, shuffle, seed 42): 3,807 train / 952 validation. Training used inverse-frequency sampling with replacement, grayscale replicated to three channels, 224x224 resize, ImageNet normalization, mild affine and brightness/contrast augmentation. Baseline: one epoch of head training. Other CNNs: three epochs of layer4 and head tuning from the same baseline, Adam with learning rates 1e-4 and 1e-3 respectively, best validation-loss checkpoint. Border masking randomly replaces lateral strips with image-mean intensity. PSPNet produces 512x512 pulmonary masks, thresholded at 0.5; masks outside 10–75% coverage fall back to the original image. Seven development masks were below 10%, all pneumonia-labeled.

## Repository and usage

Python 3.12 recommended. Install compatible PyTorch and torchvision from the [official instructions](https://pytorch.org/get-started/locally/) for your CPU/GPU, then:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter lab
```

Place the dataset at `data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`. The original split manifests are included in `results/splits/{train,validation,test}.csv`. The validation manifest refers to physical files under `train/`. Use these manifests for the historical split rather than regenerating them. Trained model weights are not included in this repository; exact checkpoint evaluation requires the original saved weights, otherwise retrain using the provided notebooks. Checkpoints are `resnet18_baseline.pth`, `resnet18_finetuned.pth`, `resnet18_robust.pth`, `resnet18_lung_guided.pth` in the project root. For lung-guided evaluation, place masks under `data/lung_masks/{train,test}/{NORMAL,PNEUMONIA}` or enable mask generation in notebook 05. Data, masks and checkpoints are excluded from Git. Verify data/weight redistribution terms before sharing any of them.

If the exact manifests are unavailable, `python scripts/rebuild_splits.py` reconstructs them using sorted filenames. Reconstructed membership may differ from the historical run; retrain rather than evaluating old checkpoints on a reconstructed development split.

Run the numbered notebooks in `notebooks/`. They share code in `src/` and load the local manifests/checkpoints by default. Retraining and mask generation require an explicit flag; regenerated checkpoints have separate names. The original notebook's exact stochastic training state was not saved; new runs set seeds for improved reproducibility but need not match reported metrics. The original test metrics and training histories are available in `results/final_metrics.csv` and `results/training_histories.json`. The `reported_*` CSV/JSON files preserve rounded historical results and are used for the summary figures. The metadata-only control is reported on validation only.

![Comparison of all five test classifiers](results/figures/reported_test_comparison.png)

![Reported validation occlusion metrics](results/figures/reported_robustness.png)

## Limitations

The original test was inspected before the border masking and lung-guided experiments, so all subsequent test comparisons are exploratory, not a fresh independent confirmation. One run per strategy, no confidence intervals or verified patient IDs; distribution shift, probability saturation and segmentation artifacts can affect metrics. PSPNet has not been validated on this pediatric dataset against manual masks. Occlusion can remove useful anatomy and create out-of-distribution inputs. Explanation agreement is not causal or clinical validation. No diagnosis or treatment use.

## References

- Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell (2018), doi:10.1016/j.cell.2018.02.010.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391).
- Ribeiro et al., [Why Should I Trust You?](https://arxiv.org/abs/1602.04938).
- Lundberg & Lee, [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- [TorchXRayVision](https://github.com/mlmed/torchxrayvision) / ChestX-Det PSPNet pretrained segmentation.
