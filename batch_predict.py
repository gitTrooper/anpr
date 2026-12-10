import os
import argparse
import json
import cv2
import numpy as np
import paddle
from train import ANPRModel
from predict import preprocess_image, predict_full_license_plate

def load_model(model_path, char_map_path, max_length):
    with open(char_map_path, 'r') as f:
        mapping_data = json.load(f)
        if 'char_to_idx' in mapping_data:
            char_to_idx = mapping_data['char_to_idx']
            pad_idx = mapping_data.get('pad_idx', len(char_to_idx))
        else:
            char_to_idx = mapping_data
            pad_idx = len(char_to_idx)

    num_classes = len(char_to_idx) + 1
    model = ANPRModel(num_classes=num_classes, max_length=max_length)
    model.set_state_dict(paddle.load(model_path))
    model.eval()
    return model, char_to_idx, pad_idx

def predict_folder(folder_path, model, char_to_idx, pad_idx):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    correct = 0
    total = 0

    for image_file in image_files:
        image_path = os.path.join(folder_path, image_file)
        try:
            preprocessed_img, _ = preprocess_image(image_path, display=False)
            predicted_plate, _, _ = predict_full_license_plate(model, preprocessed_img, char_to_idx, pad_idx)
            expected = os.path.splitext(image_file)[0]
            is_correct = predicted_plate.upper() == expected.upper()
            print(f"[{image_file}] → GT: {expected.upper()} | Pred: {predicted_plate.upper()} | {'✓' if is_correct else '✗'}")
            total += 1
            if is_correct:
                correct += 1
        except Exception as e:
            print(f"[{image_file}] → Error during prediction: {str(e)}")

    print(f"\nTotal Correct Predictions: {correct} / {total}")

def main():
    parser = argparse.ArgumentParser(description='Batch license plate recognition from folder')
    parser.add_argument('--folder', type=str, required=True, help='Path to folder containing images')
    parser.add_argument('--model', type=str, default='models/anpr_model.pdparams', help='Path to trained model')
    parser.add_argument('--char_map', type=str, default='models/char_map.json', help='Path to character mapping')
    parser.add_argument('--max_length', type=int, default=10, help='Maximum license plate length')
    args = parser.parse_args()

    if paddle.device.cuda.device_count() > 0:
        paddle.device.set_device('gpu:0')
        print("Using GPU for inference")
    else:
        paddle.device.set_device('cpu')
        print("Using CPU for inference")

    model, char_to_idx, pad_idx = load_model(args.model, args.char_map, args.max_length)
    predict_folder(args.folder, model, char_to_idx, pad_idx)

if __name__ == "__main__":
    main()
