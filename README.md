# Indian Number Plate Recognition (ANPR)

<div align="center">

**Computer vision proof of work | Indian vehicle plate recognition**

<img src="output/pred_BR02GC7634.jpg" alt="ANPR prediction output showing the exact plate match BR02GC7634" width="720">

<img src="output/pred_UP33CF3010.png" alt="ANPR prediction output showing the exact plate match UP33CF3010" width="720">

### Showcase result: 100% exact match (2 of 2 images)

*Both displayed samples are exact matches. This 2-image showcase is illustrative, not an overall model accuracy metric.*

</div>

| Project | Training data | Model | Framework |
| --- | --- | --- | --- |
| APK Infratech Pvt. Ltd. proof of work | 26,000+ Indian plate images | ResNet-50 with character-position classifiers | PaddlePaddle |

## Project Overview

This project demonstrates an end-to-end ANPR training workflow for Indian vehicle plates, including dataset preparation, image preprocessing, model training, validation, and prediction visualization. The project used a custom image-processing pipeline before recognition to improve input quality.

This public repository is a representative portfolio implementation, **not the original production model delivered to APK Infratech Pvt. Ltd.** The production system used a stronger architecture and more advanced preprocessing, and achieved better accuracy.

The included model uses a pretrained ResNet-50 feature extractor with a separate classifier for each character position. In the training code, images are labeled from their filenames (for example, `UP33CF3010.jpg`), converted to RGB, resized with aspect ratio preserved, centered on a 224 x 224 canvas, and ImageNet-normalized.

## Training Results

The included plot shows training and validation loss and accuracy from a 100-epoch run. Validation accuracy settles in the mid-90% range for **character-level accuracy**. This metric counts correctly classified character positions; it is not the percentage of plates transcribed perfectly. No overall whole-plate exact-match benchmark is claimed in this repository.

<p align="center">
	<img src="models/training_history.png" alt="Training and validation loss and character-level accuracy over 100 epochs" width="900">
</p>

## Showcase Predictions

The images above show matching predictions for `BR02GC7634` and `UP33CF3010`. They illustrate the workflow, not model generalization or a test-set score. The displayed confidence values are produced by the inference pipeline and should not be treated as calibrated probabilities.

## What's Included

- `train.py` - dataset splitting, character-map creation, model definition, training, validation, and training-curve export.
- `image_predict.py` - folder evaluation with expected-versus-predicted labels and annotated result images.
- `batch_predict.py` - folder prediction summary in the terminal.
- `models/` - model checkpoints, character map, and training plot.
- `output/` - prediction examples, including the showcase image above.

The original training dataset is not included. The inference scripts import `preprocess_image` and `predict_full_license_plate` from `predict.py`, which is not present in this public repository. As a result, inference commands below require that project-specific module to be supplied before they can run. The full custom preprocessing/inference pipeline is not reproducible from this repository alone.

## Setup

Use a Python version and PaddlePaddle build compatible with your operating system and hardware. For GPU use, install the PaddlePaddle GPU package matching your CUDA environment; CPU installations may need the CPU PaddlePaddle package instead of the GPU dependency listed in `requirements.txt`.

```bash
git clone https://github.com/gitTrooper/anpr.git
cd anpr
python -m venv .venv
```

Activate the virtual environment, then install the project dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the Model

Provide a directory of plate images whose filenames (without extensions) contain the ground-truth plate text. Images must be directly inside the directory; the training script does not recursively scan the source directory.

```text
data/
	train_images/
		UP33CF3010.jpg
		BR02GC7634.jpg
		...
```

Run training from the repository root:

```bash
python train.py --data_path data/train_images --train_ratio 0.8 --batch_size 8 --num_epochs 100 --learning_rate 0.0001 --max_length 10
```

The default split is 80% training and 20% validation. Training writes the character map to `models/char_map.json`, the checkpoint to `models/anpr_model.pdparams`, and (when Matplotlib is available) the curves to `models/training_history.png`. The model uses pretrained ResNet-50 weights, which may need to be downloaded on the first run. The dataset is not bundled, so training requires your own labeled images.

To reproduce the included curve length, use 100 epochs as in the command above. The script's default is 10 epochs. When running a fresh split, the script clears files in its existing `data/training/class` and `data/testing/class` folders before copying the new split.

## Run Inference

After supplying the missing project-specific `predict.py` module, pass a folder of plate images to either script:

```bash
# Print each prediction and a total exact-match count
python batch_predict.py --folder data/test_images

# Also write annotated visualizations and character-level evaluation
python image_predict.py --folder data/test_images --output results
```

Both scripts accept optional `--model`, `--char_map`, and `--max_length` arguments. `image_predict.py` expects filenames to contain the ground-truth plate text so it can calculate evaluation metrics; use labeled test images for meaningful results.

## Scope and Limitations

- This repository is a portfolio demonstration, not the original APK Infratech production deliverable.
- The 26,000+ image dataset and full original preprocessing pipeline are not included.
- Validation accuracy shown in the plot is character-level and should not be interpreted as whole-plate exact-match accuracy.
- The 100% showcase result refers only to the single displayed image; it is not a representative benchmark.
- Performance depends on image quality, plate visibility, data coverage, and the preprocessing pipeline.
- The code and checkpoints are provided for demonstration. Evaluate and validate the model on the intended deployment data before relying on its predictions.

## Project Context

This work demonstrates experience with computer-vision model training and fine-tuning, labeled image dataset preparation, OCR-style sequence recognition, preprocessing, evaluation, and inference-result presentation. For freelance projects involving model training, fine-tuning, or applied AI, contact me through my portfolio profile.
