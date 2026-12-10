import os
import random
import shutil
import argparse
import numpy as np
from tqdm import tqdm
import cv2
from collections import defaultdict

import paddle
import paddle.nn as nn
import paddle.optimizer as optim
from paddle.io import Dataset, DataLoader
from paddle.vision.transforms import transforms
from paddle.vision.models import resnet50

def create_directory_structure():
    """Create the necessary directory structure for the project."""
    os.makedirs('data/training/class', exist_ok=True)
    os.makedirs('data/testing/class', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    print("Directory structure created.")

def split_dataset(data_path, train_ratio=0.8):
    """Split the dataset into training and testing sets."""
    # Path to your dataset
    train_data_path = 'data/training/class'  # Path to store training data
    valid_data_path = 'data/testing/class'  # Path to store validation data

    # Clear existing data
    for folder in [train_data_path, valid_data_path]:
        for file in os.listdir(folder):
            file_path = os.path.join(folder, file)
            if os.path.isfile(file_path):
                os.remove(file_path)

    # Get a list of all images in the dataset directory
    image_files = [file for file in os.listdir(data_path) 
                   if file.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Shuffle the image files randomly
    random.shuffle(image_files)

    # Calculate the number of images for training and validation
    num_train = int(len(image_files) * train_ratio)
    num_valid = len(image_files) - num_train

    # Copy images to the training directory
    print("Copying training images...")
    for image_file in tqdm(image_files[:num_train]):
        src_path = os.path.join(data_path, image_file)
        dst_path = os.path.join(train_data_path, image_file)
        shutil.copy(src_path, dst_path)

    # Copy images to the validation directory
    print("Copying validation images...")
    for image_file in tqdm(image_files[num_train:]):
        src_path = os.path.join(data_path, image_file)
        dst_path = os.path.join(valid_data_path, image_file)
        shutil.copy(src_path, dst_path)

    # Extract unique characters from filenames to create character mapping
    all_chars = set()
    for image_file in image_files:
        # Extract plate number from filename (assumes filename is the license plate number)
        plate_number = os.path.splitext(image_file)[0]
        for char in plate_number:
            all_chars.add(char)
    
    # Create character to index mapping
    char_to_idx = {char: idx for idx, char in enumerate(sorted(all_chars))}
    
    # Add a special token for padding (will be used for variable length plates)
    pad_idx = len(char_to_idx)
    
    # Save the mapping for later use
    import json
    mapping_data = {
        'char_to_idx': char_to_idx,
        'pad_idx': pad_idx
    }
    with open('models/char_map.json', 'w') as f:
        json.dump(mapping_data, f)
    
    print(f"Character map created with {len(char_to_idx)} unique characters")
    print(f"Padding index: {pad_idx}")
    print(f"Train data: {num_train} images")
    print(f"Validation data: {num_valid} images")
    
    return char_to_idx

def resize_with_padding(image, target_size=(224, 224)):
    h, w = image.shape[:2]
    scale = min(target_size[0] / h, target_size[1] / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create a black canvas and paste the resized image onto it
    canvas = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
    top = (target_size[0] - new_h) // 2
    left = (target_size[1] - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized

    return canvas

class ANPRDataset(Dataset):
    def __init__(self, data_path, char_to_idx, max_length=10, transform=None):
        self.data_path = data_path
        self.char_to_idx = char_to_idx
        self.transform = transform
        self.max_length = max_length
        
        # Special index for padding
        self.pad_idx = len(char_to_idx)  # Use this as padding index
        
        # Get all image files in the data directory
        self.image_files = []
        for root, _, files in os.walk(data_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(root, file))
        
        print(f"Loaded {len(self.image_files)} images from {data_path}")
        
    def __getitem__(self, index):
        # Load image
        img_path = self.image_files[index]
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to fixed dimensions
        image = resize_with_padding(image, (224, 224))

        
        # Get the license plate number from the filename
        plate_number = os.path.basename(img_path)
        plate_number = os.path.splitext(plate_number)[0]
        
        # Convert each character to its corresponding index
        labels = []
        for char in plate_number[:self.max_length]:  # Limit to max_length
            labels.append(self.char_to_idx.get(char, 0))
        
        # Pad with pad_idx if license plate is shorter than max_length
        while len(labels) < self.max_length:
            labels.append(self.pad_idx)
        
        # Convert to float and normalize to [0,1]
        image = image.astype('float32') / 255.0
        
        # Convert to CHW format (channels first)
        image = image.transpose((2, 0, 1))
        
        # Apply normalization manually
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        image = (image - mean) / std
        
        # Convert to paddle tensor
        image = paddle.to_tensor(image)
        labels = paddle.to_tensor(labels)
        
        return image, labels
        
    def __len__(self):
        return len(self.image_files)

class ANPRModel(nn.Layer):
    def __init__(self, num_classes, max_length=10):
        super(ANPRModel, self).__init__()
        self.base_model = resnet50(pretrained=True)
        self.max_length = max_length  # Maximum length of license plate
        
        # Get feature extractor from ResNet50
        in_features = 2048  # ResNet50's last layer output features
        self.base_model.fc = nn.Identity()
        
        # Add sequential prediction layers
        self.feature_layer = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1D(512),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # Create a separate classifier for each character position
        self.char_classifiers = nn.LayerList([
            nn.Linear(512, num_classes) for _ in range(max_length)
        ])

    def forward(self, x):
        # Extract features from the base model
        features = self.base_model(x)
        # Process features through shared feature layer
        features = self.feature_layer(features)
        
        # Apply each character classifier
        outputs = []
        for i in range(self.max_length):
            outputs.append(self.char_classifiers[i](features))
            
        return outputs  # List of predictions, one for each character position

def fine_tune(train_data_path, valid_data_path, char_to_idx, batch_size, num_epochs, learning_rate, max_length=10):
    """Fine-tune the model on the provided dataset."""
    # Enable GPU training
    if paddle.device.cuda.device_count() > 0:
        paddle.device.set_device('gpu:0')
        print(f"Using GPU: {paddle.device.get_device()}")
    else:
        paddle.device.set_device('cpu')
        print("GPU not available, using CPU")

    # Create custom datasets for training and validation
    print("Loading datasets...")
    train_dataset = ANPRDataset(train_data_path, char_to_idx, max_length=max_length)
    valid_dataset = ANPRDataset(valid_data_path, char_to_idx, max_length=max_length)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    
    # Number of classes is the number of unique characters + padding token
    num_classes = len(char_to_idx) + 1  # +1 for padding token
    print(f"Training model for {num_classes} classes with max sequence length {max_length}")

    # Create the model instance
    print("Initializing model...")
    model = ANPRModel(num_classes, max_length=max_length)

    # Set up the loss function with label smoothing for better stability
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    pad_idx = len(char_to_idx)  # Use this as padding index

    # Set up the optimizer with gradient clipping
    clip_norm = 1.0
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate, T_max=num_epochs)
    optimizer = paddle.optimizer.Adam(
        learning_rate=scheduler,
        parameters=model.parameters(),
        weight_decay=1e-4,
        grad_clip=nn.ClipGradByNorm(clip_norm=clip_norm)
    )

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    # Set up the training loop
    print(f"Starting training for {num_epochs} epochs...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_chars = 0
        
        train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch in train_progress:
            images, labels = batch

            # Forward pass
            outputs = model(images)  # List of tensors, one for each character position
            
            # Calculate loss and accuracy
            batch_loss = 0
            batch_correct = 0
            batch_total = 0
            
            for i, char_output in enumerate(outputs):
                char_labels = labels[:, i]
                
                # Skip loss calculation for positions that are all padding
                if paddle.all(char_labels == pad_idx).item():
                    continue
                
                # Calculate loss for this character position
                pos_loss = criterion(char_output, char_labels)
                batch_loss += pos_loss
                
                # Calculate accuracy
                predicted = paddle.argmax(char_output, axis=1)
                # Only count non-padding positions
                mask = (char_labels != pad_idx)
                if paddle.sum(mask).item() > 0:
                    correct = paddle.sum(predicted[mask] == char_labels[mask]).item()
                    batch_correct += correct
                    batch_total += paddle.sum(mask).item()
            
            # Average loss across all character positions
            if batch_loss > 0:
                batch_loss = batch_loss / len(outputs)
            
            # Backward pass and optimization
            batch_loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            
            # Update running totals
            total_loss += batch_loss.item()
            total_correct += batch_correct
            total_chars += batch_total
            
            # Update progress bar
            accuracy = batch_correct / batch_total if batch_total > 0 else 0
            train_progress.set_postfix(loss=batch_loss.item(), acc=accuracy)

        # Compute average loss and accuracy for the epoch
        avg_loss = total_loss / len(train_loader)
        avg_acc = total_correct / total_chars if total_chars > 0 else 0
        history['train_loss'].append(avg_loss)
        history['train_acc'].append(avg_acc)

        # Validation phase
        model.eval()
        total_val_loss = 0.0
        total_correct = 0
        total_chars = 0
        
        valid_progress = tqdm(valid_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Valid]")
        for batch in valid_progress:
            images, labels = batch

            # Forward pass
            outputs = model(images)  # List of tensors, one for each character position
            
            # Calculate loss and accuracy
            batch_loss = 0
            batch_correct = 0
            batch_total = 0
            
            for i, char_output in enumerate(outputs):
                char_labels = labels[:, i]
                
                # Skip loss calculation for positions that are all padding
                if paddle.all(char_labels == pad_idx).item():
                    continue
                
                # Calculate loss for this character position
                pos_loss = criterion(char_output, char_labels)
                batch_loss += pos_loss
                
                # Calculate accuracy
                predicted = paddle.argmax(char_output, axis=1)
                # Only count non-padding positions
                mask = (char_labels != pad_idx)
                if paddle.sum(mask).item() > 0:
                    correct = paddle.sum(predicted[mask] == char_labels[mask]).item()
                    batch_correct += correct
                    batch_total += paddle.sum(mask).item()
            
            # Average loss across all character positions
            if batch_loss > 0:
                batch_loss = batch_loss / len(outputs)
            
            # Update running totals
            total_val_loss += batch_loss.item()
            total_correct += batch_correct
            total_chars += batch_total
            
            # Update progress bar
            accuracy = batch_correct / batch_total if batch_total > 0 else 0
            valid_progress.set_postfix(loss=batch_loss.item(), acc=accuracy)

        # Compute validation metrics
        val_loss = total_val_loss / len(valid_loader) 
        val_acc = total_correct / total_chars if total_chars > 0 else 0
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Update learning rate scheduler
        scheduler.step()
        current_lr = optimizer.get_lr()

        # Print training progress
        print(f"Epoch [{epoch+1}/{num_epochs}], LR: {current_lr:.6f}")
        print(f"  Train - Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.4f}")
        print(f"  Valid - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
        
    # Save the trained model
    model_save_path = os.path.join('models', 'anpr_model.pdparams')
    paddle.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")
    
    # Plot training history if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 5))
        
        # Plot training & validation loss
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training and Validation Loss')
        
        # Plot training & validation accuracy
        plt.subplot(1, 2, 2)
        plt.plot(history['train_acc'], label='Train Accuracy')
        plt.plot(history['val_acc'], label='Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Training and Validation Accuracy')
        
        plt.tight_layout()
        plt.savefig('models/training_history.png')
        print("Training history plot saved to models/training_history.png")
    except ImportError:
        print("Matplotlib not available. Skipping training history plot.")
        
    return model, history

def main():
    parser = argparse.ArgumentParser(description='Train an ANPR model')
    parser.add_argument('--data_path', type=str, default='data/train_images',
                        help='Path to the original dataset')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Ratio of training data (default: 0.8)')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training (default: 8)')
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='Number of epochs to train (default: 10)')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='Learning rate (default: 0.0001)')
    parser.add_argument('--skip_split', action='store_true',
                        help='Skip dataset splitting if already done')
    parser.add_argument('--max_length', type=int, default=10,
                        help='Maximum length of license plate (default: 10)')
    
    args = parser.parse_args()
    
    # Create directory structure
    create_directory_structure()
    
    # Split dataset if needed and get character mapping
    char_to_idx = None
    if not args.skip_split:
        char_to_idx = split_dataset(args.data_path, args.train_ratio)
    else:
        # Load existing character mapping
        import json
        try:
            with open('models/char_map.json', 'r') as f:
                mapping_data = json.load(f)
                if isinstance(mapping_data, dict) and 'char_to_idx' in mapping_data:
                    char_to_idx = mapping_data['char_to_idx']
                else:
                    # Handle old format
                    char_to_idx = mapping_data
            print(f"Loaded existing character map with {len(char_to_idx)} characters")
        except FileNotFoundError:
            print("Character map not found. Please run without --skip_split first.")
            return
    
    # Fine-tune the model
    fine_tune(
        train_data_path='data/training',
        valid_data_path='data/testing',
        char_to_idx=char_to_idx,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length
    )
    
    print("\nTraining completed successfully!")
    print("\nTo use the model for inference, you can load it with:")
    print("```python")
    print("model = ANPRModel(num_classes=len(char_to_idx)+1, max_length=10)")
    print("model.set_state_dict(paddle.load('models/anpr_model.pdparams'))")
    print("```")

if __name__ == "__main__":
    main()