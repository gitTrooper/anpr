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

def calculate_character_accuracy(predicted, expected):
    """Calculate character-level accuracy between predicted and expected strings"""
    predicted = predicted.upper().strip()
    expected = expected.upper().strip()
    
    if len(predicted) == 0 and len(expected) == 0:
        return 1.0
    
    if len(predicted) == 0 or len(expected) == 0:
        return 0.0
    
    # Pad strings to same length for comparison
    max_len = max(len(predicted), len(expected))
    predicted_padded = predicted.ljust(max_len, ' ')
    expected_padded = expected.ljust(max_len, ' ')
    
    correct_chars = sum(1 for p, e in zip(predicted_padded, expected_padded) if p == e)
    return correct_chars / max_len

def create_visualization(image_path, predicted_plate, expected_plate, char_accuracy, output_path):
    """Create visualization image with prediction results"""
    # Load original image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Could not load image {image_path}")
        return

    # Resize image if too large
    height, width = image.shape[:2]
    max_width = 800
    if width > max_width:
        scale = max_width / width
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = cv2.resize(image, (new_width, new_height))
        height, width = new_height, new_width

    # Text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2

    # Prepare texts
    pred_text = f"Predicted: {predicted_plate.upper()}"
    exp_text = f"Expected: {expected_plate.upper()}"
    acc_text = f"Character Accuracy: {char_accuracy:.2%}"
    is_correct = predicted_plate.upper() == expected_plate.upper()
    result_text = "CORRECT ✓" if is_correct else "INCORRECT ✗"

    # Calculate required width for texts
    all_texts = [pred_text, exp_text, acc_text, result_text]
    text_widths = [cv2.getTextSize(t, font, font_scale, thickness)[0][0] for t in all_texts]
    required_width = max(width, max(text_widths) + 20)

    # Create a larger canvas if needed
    text_height = 120
    canvas = np.ones((height + text_height, required_width, 3), dtype=np.uint8) * 255
    canvas[:height, :width] = image  # paste image into canvas

    # Text colors
    pred_color = (0, 150, 0)
    exp_color = (0, 0, 150)
    acc_color = (0, 150, 0) if char_accuracy > 0.8 else (0, 100, 200) if char_accuracy > 0.5 else (0, 0, 200)
    result_color = (0, 200, 0) if is_correct else (0, 0, 200)

    # Draw texts
    y_offset = height + 25
    line_spacing = 30
    cv2.putText(canvas, pred_text, (10, y_offset), font, font_scale, pred_color, thickness)
    cv2.putText(canvas, exp_text, (10, y_offset + line_spacing), font, font_scale, exp_color, thickness)
    cv2.putText(canvas, acc_text, (10, y_offset + 2 * line_spacing), font, font_scale, acc_color, thickness)
    cv2.putText(canvas, result_text, (10, y_offset + 3 * line_spacing), font, font_scale, result_color, thickness)

    # Save the visualization
    cv2.imwrite(output_path, canvas)


def predict_folder(folder_path, model, char_to_idx, pad_idx, output_folder):
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    correct = 0
    total = 0
    total_char_accuracy = 0.0

    for image_file in image_files:
        image_path = os.path.join(folder_path, image_file)
        try:
            preprocessed_img, _ = preprocess_image(image_path, display=False)
            predicted_plate, _, _ = predict_full_license_plate(model, preprocessed_img, char_to_idx, pad_idx)
            expected = os.path.splitext(image_file)[0]
            
            # Calculate character-level accuracy
            char_accuracy = calculate_character_accuracy(predicted_plate, expected)
            total_char_accuracy += char_accuracy
            
            is_correct = predicted_plate.upper() == expected.upper()
            print(f"[{image_file}] → GT: {expected.upper()} | Pred: {predicted_plate.upper()} | Char Acc: {char_accuracy:.2%} | {'✓' if is_correct else '✗'}")
            
            # Create visualization
            output_filename = f"result_{os.path.splitext(image_file)[0]}.jpg"
            output_path = os.path.join(output_folder, output_filename)
            create_visualization(image_path, predicted_plate, expected, char_accuracy, output_path)
            
            total += 1
            if is_correct:
                correct += 1
                
        except Exception as e:
            print(f"[{image_file}] → Error during prediction: {str(e)}")

    # Print summary statistics
    print(f"\n{'='*60}")
    print(f"SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Total Images Processed: {total}")
    print(f"Exact Match Accuracy: {correct}/{total} ({correct/total:.2%} if total > 0 else 0)")
    print(f"Average Character Accuracy: {total_char_accuracy/total:.2%}" if total > 0 else "N/A")
    print(f"Visualization images saved to: {output_folder}")

def main():
    parser = argparse.ArgumentParser(description='Batch license plate recognition from folder with visualization')
    parser.add_argument('--folder', type=str, required=True, help='Path to folder containing images')
    parser.add_argument('--model', type=str, default='models/anpr_model.pdparams', help='Path to trained model')
    parser.add_argument('--char_map', type=str, default='models/char_map.json', help='Path to character mapping')
    parser.add_argument('--max_length', type=int, default=10, help='Maximum license plate length')
    parser.add_argument('--output', type=str, default='results', help='Output folder for visualization images')
    args = parser.parse_args()

    if paddle.device.cuda.device_count() > 0:
        paddle.device.set_device('gpu:0')
        print("Using GPU for inference")
    else:
        paddle.device.set_device('cpu')
        print("Using CPU for inference")

    model, char_to_idx, pad_idx = load_model(args.model, args.char_map, args.max_length)
    predict_folder(args.folder, model, char_to_idx, pad_idx, args.output)

if __name__ == "__main__":
    main()