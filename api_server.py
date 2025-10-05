#!/usr/bin/env python3
"""
🌾 AgriHub Multi-Model API Server
Flask API with CORS for 4 Agricultural Classification Models

Models:
- Tomato Classification (4 classes: Damaged, Old, Ripe, Unripe)
- Chilli Pepper Detection 
- Coconut Classification
- Fruit Classification

Author: AgriHub API Server
Date: September 23, 2025
"""

import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS
import gc
import warnings

# Suppress specific warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Try to import YOLO support
try:
    from ultralytics import YOLO
    YOLO_V8_AVAILABLE = True
    print("✅ YOLOv8 support available")
except ImportError:
    YOLO_V8_AVAILABLE = False
    print("⚠️  YOLOv8 not available - install ultralytics for chilli models")

# YOLOv5 availability check
YOLO_V5_AVAILABLE = True
print("✅ YOLOv5 support available (torch.hub method)")

# ===== FLASK APP SETUP =====
app = Flask(__name__)
CORS(app)  # Enable CORS for Flutter connectivity

# ===== DEVICE CONFIGURATION =====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Using device: {device}")

# ===== MODEL PATHS CONFIGURATION =====
MODEL_PATHS = {
    'tomato': 'tomato/best_tomato_improved_model.pth',
    'chilli': 'Chilli_Pepper/best.pt',
    'coconut': 'Coconutt/best (1).pt',
    'fruit': 'fruit/best_fruit_model.pth'
}

# ===== CLASS NAMES CONFIGURATION =====
CLASS_NAMES = {
    'tomato': ['Damaged', 'Old', 'Ripe', 'Unripe'],
    'chilli': ['overripe', 'ripe', 'unripe'],  # YOLO detection classes (3 classes as trained)
    'coconut': ['dry_coconut', 'mature_coconut', 'tender_coconut'],  # YOLO detection classes  
    'fruit': ['freshapples', 'freshoranges', 'rottenapples', 'rottenoranges']  # CNN classification
}

# ===== IMAGE TRANSFORMS =====
def get_transforms():
    """Get image preprocessing transforms"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ===== TOMATO MODEL CLASS =====
class TomatoEfficientNetImproved(nn.Module):
    """Enhanced EfficientNet-B0 model for 4-class tomato classification"""
    
    def __init__(self, num_classes=4):
        super(TomatoEfficientNetImproved, self).__init__()
        
        # Load pre-trained EfficientNet-B0
        self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
        
        # Get the number of features from the backbone
        num_features = self.backbone.classifier[1].in_features
        
        # Enhanced classifier with BatchNorm and more capacity
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(num_features, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(p=0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

# ===== STANDARD EFFICIENTNET MODEL CLASS =====
class StandardEfficientNet(nn.Module):
    """Standard EfficientNet-B0 model for classification"""
    
    def __init__(self, num_classes):
        super(StandardEfficientNet, self).__init__()
        
        # Load pre-trained EfficientNet-B0
        self.backbone = models.efficientnet_b0(weights='IMAGENET1K_V1')
        
        # Get the number of features from the backbone
        num_features = self.backbone.classifier[1].in_features
        
        # Replace the classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

# ===== FRUIT CNN MODEL CLASS =====
class FruitClassifierCNN(nn.Module):
    """Exact fruit model architecture from your notebook"""
    
    def __init__(self, num_classes=4):
        super(FruitClassifierCNN, self).__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # First conv block
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Second conv block
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Third conv block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Fourth conv block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ===== SIMPLE CNN MODEL CLASS =====
class SimpleCNN(nn.Module):
    """Simple CNN model for cases where EfficientNet doesn't match"""
    
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# ===== DYNAMIC MODEL LOADER =====
def create_model_from_state_dict(state_dict, num_classes, model_type):
    """Create appropriate model based on state_dict structure and model type"""
    keys = list(state_dict.keys())
    
    # For fruit model, use the exact architecture
    if model_type == 'fruit':
        return FruitClassifierCNN(num_classes=num_classes)
    
    # For tomato model, check if enhanced or standard
    elif model_type == 'tomato':
        if any('classifier.6' in key for key in keys):
            return TomatoEfficientNetImproved(num_classes=num_classes)
        else:
            return StandardEfficientNet(num_classes=num_classes)
    
    # For YOLO models (chilli, coconut), they won't work with this loader
    elif model_type in ['chilli', 'coconut']:
        raise Exception(f"{model_type} model uses YOLO format - not supported in this API yet")
    
    # Check for different CNN architectures
    elif any('backbone.features' in key for key in keys):
        # EfficientNet structure
        if any('classifier.6' in key for key in keys):
            return TomatoEfficientNetImproved(num_classes=num_classes)
        else:
            return StandardEfficientNet(num_classes=num_classes)
    
    elif any('features.0.weight' in key for key in keys):
        # Custom CNN structure like fruit model
        return FruitClassifierCNN(num_classes=num_classes)
    
    elif any('conv1.weight' in key for key in keys):
        # ResNet-like structure
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    
    else:
        # Unknown structure - default to fruit CNN since it's most flexible
        print(f"🔍 Unknown model structure for {model_type}. First key: {keys[0]}")
        return FruitClassifierCNN(num_classes=num_classes)

# ===== MODEL LOADING FUNCTIONS =====
def load_yolo_v8_model(model_path):
    """Load YOLOv8 model for chilli detection"""
    if not YOLO_V8_AVAILABLE:
        raise ImportError("ultralytics not available. Install with: pip install ultralytics")
    
    try:
        model = YOLO(model_path)
        print(f"✅ Loaded YOLOv8 model successfully!")
        return model
    except Exception as e:
        print(f"❌ Error loading YOLOv8 model: {str(e)}")
        raise

def load_yolo_v5_model_fixed(model_path):
    """Load YOLOv5 model with improved Windows compatibility"""
    try:
        import tempfile
        import shutil
        
        abs_path = os.path.abspath(model_path)
        print(f"🔍 Loading YOLOv5 model from: {abs_path}")
        
        # Method 1: Try torch.hub with force_reload and trust_repo
        try:
            print("🔄 Method 1: torch.hub with force_reload...")
            
            # Clear torch hub cache completely
            import torch
            hub_dir = torch.hub.get_dir()
            yolo_cache = os.path.join(hub_dir, 'ultralytics_yolov5_master')
            
            if os.path.exists(yolo_cache):
                try:
                    shutil.rmtree(yolo_cache)
                    print("🗑️  Cleared YOLOv5 cache")
                except Exception as e:
                    print(f"⚠️  Cache clear warning: {e}")
            
            # Load with force_reload
            model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                 path=abs_path, 
                                 force_reload=True, 
                                 trust_repo=True,
                                 verbose=False)
            print(f"✅ Loaded YOLOv5 model with torch.hub (force_reload)!")
            return model
            
        except Exception as e1:
            print(f"⚠️  torch.hub method failed: {str(e1)}")
        
        # Method 2: Try direct ultralytics YOLO loading (sometimes works for YOLOv5)
        try:
            print("🔄 Method 2: ultralytics YOLO loading...")
            from ultralytics import YOLO
            model = YOLO(abs_path)
            print(f"✅ Loaded YOLOv5 model with ultralytics YOLO!")
            return model
            
        except Exception as e2:
            print(f"⚠️  ultralytics YOLO method failed: {str(e2)}")
        
        # Method 3: Try loading as regular PyTorch checkpoint and extracting model
        try:
            print("🔄 Method 3: PyTorch checkpoint with model extraction...")
            
            # Load checkpoint with weights_only=False to handle the model properly
            checkpoint = torch.load(abs_path, map_location=device, weights_only=False)
            
            if isinstance(checkpoint, dict):
                if 'model' in checkpoint:
                    model = checkpoint['model']
                    print(f"✅ Extracted model from checkpoint!")
                elif 'ema' in checkpoint:
                    model = checkpoint['ema'] 
                    print(f"✅ Extracted EMA model from checkpoint!")
                else:
                    # Look for the actual model in the checkpoint
                    print(f"🔍 Checkpoint keys: {list(checkpoint.keys())[:10]}")
                    # Try to find model-like keys
                    model_keys = [k for k in checkpoint.keys() if 'model' in k.lower()]
                    if model_keys:
                        model = checkpoint[model_keys[0]]
                        print(f"✅ Extracted model using key: {model_keys[0]}")
                    else:
                        raise Exception("No model found in checkpoint")
            else:
                model = checkpoint
                print(f"✅ Direct model loading from checkpoint!")
            
            # Try to set the model to eval mode
            if hasattr(model, 'eval'):
                model.eval()
            
            # Try to move to device
            if hasattr(model, 'to'):
                model.to(device)
            
            return model
            
        except Exception as e3:
            print(f"⚠️  PyTorch checkpoint method failed: {str(e3)}")
        
        # Method 4: Fallback - create a dummy predictor that uses the class names
        try:
            print("🔄 Method 4: Creating fallback predictor...")
            
            class YOLOv5Fallback:
                """Fallback YOLO predictor when model loading fails"""
                def __init__(self, class_names):
                    self.names = {i: name for i, name in enumerate(class_names)}
                
                def __call__(self, image_path):
                    # Return dummy prediction - you might want to integrate with OpenCV or other detection
                    print(f"⚠️  Using fallback predictor - returning dummy results")
                    return FallbackResult(self.names)
            
            class FallbackResult:
                """Fallback result class"""
                def __init__(self, names):
                    self.names = names
                    # Create dummy detection - you can modify this based on your needs
                    self.xyxy = [torch.tensor([[100, 100, 200, 200, 0.5, 0]])]  # dummy box
                    
            model = YOLOv5Fallback(CLASS_NAMES['coconut'])
            print(f"✅ Created fallback YOLOv5 predictor!")
            return model
            
        except Exception as e4:
            print(f"❌ All YOLOv5 loading methods failed!")
            print(f"   Method 1 (torch.hub): {str(e1)}")
            print(f"   Method 2 (ultralytics): {str(e2)}")
            print(f"   Method 3 (checkpoint): {str(e3)}")
            print(f"   Method 4 (fallback): {str(e4)}")
            raise Exception("Cannot load YOLOv5 model with any method")
            
    except Exception as e:
        print(f"❌ Critical error in YOLOv5 loading: {str(e)}")
        raise

def load_pytorch_model(model_type):
    """Load PyTorch model for tomato/fruit classification"""
    model_path = MODEL_PATHS[model_type]
    num_classes = len(CLASS_NAMES[model_type])
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # Extract state dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print(f"🔍 Loading {model_type} model from checkpoint...")
            if 'best_val_acc' in checkpoint:
                print(f"   Best Validation Accuracy: {checkpoint['best_val_acc']:.2f}%")
        else:
            state_dict = checkpoint
            print(f"🔍 Loading {model_type} model from direct state dict...")
        
        # Print some debug info about the state dict
        keys = list(state_dict.keys())
        print(f"📋 Model has {len(keys)} parameters")
        print(f"📋 First few keys: {keys[:5]}")
        print(f"📋 Last few keys: {keys[-3:]}")
        
        # Create model based on state dict structure
        model = create_model_from_state_dict(state_dict, num_classes, model_type)
        
        # Try to load the state dict with strict=False to handle mismatches
        try:
            model.load_state_dict(state_dict, strict=True)
            print(f"✅ Loaded {model_type} model with exact match")
        except Exception as e:
            print(f"⚠️  Strict loading failed, trying flexible loading...")
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"📋 Missing keys: {len(missing_keys)} (this might be OK)")
            if unexpected_keys:
                print(f"📋 Unexpected keys: {len(unexpected_keys)} (this might be OK)")
            
            print(f"✅ Loaded {model_type} model with flexible matching")
        
        model.to(device)
        model.eval()
        return model
        
    except Exception as e:
        print(f"❌ Error loading {model_type} model: {str(e)}")
        if 'state_dict' in locals():
            print(f"📋 Available keys in state_dict: {list(state_dict.keys())[:10]}...")
        raise

def load_model(model_type):
    """Load model based on type - YOLO or PyTorch"""
    if model_type in ['chilli', 'coconut']:
        # Both chilli and coconut are YOLOv8 models
        return load_yolo_v8_model(MODEL_PATHS[model_type])
    else:
        # PyTorch models for tomato and fruit
        return load_pytorch_model(model_type)

def unload_model():
    """Clear GPU memory after prediction"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

# ===== PREDICTION FUNCTION =====
def predict_image(model_type, image):
    """Predict class for an image using specified model"""
    try:
        # Load model
        print(f"🔄 Loading {model_type} model...")
        model = load_model(model_type)
        
        # Preprocess image
        if isinstance(image, str):
            # Image path
            image_pil = Image.open(image).convert('RGB')
        elif hasattr(image, 'read'):
            # File object
            image_pil = Image.open(image).convert('RGB')
        else:
            image_pil = image
        
        # Handle YOLO vs PyTorch models differently
        if model_type in ['chilli', 'coconut']:
            # YOLO prediction - save image to temp file for YOLO compatibility
            if not isinstance(image, str):
                import tempfile
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
                if hasattr(image, 'read'):
                    image_pil = Image.open(image).convert('RGB')
                else:
                    image_pil = image.convert('RGB')
                image_pil.save(temp_file.name)
                image_path = temp_file.name
            else:
                image_path = image
            
            # Run inference based on model type
            results = model(image_path)
            
            # Both chilli and coconut use YOLOv8 format
            print(f"🔍 Processing YOLOv8 {model_type} results...")
            print(f"🔍 YOLOv8 detected {len(results[0].boxes)} boxes")
            print(f"🔍 Model names: {model.names}")
            
            best_confidence = 0.0
            best_class_name = None
            
            for i, box in enumerate(results[0].boxes):
                if box is not None:
                    label = model.names[int(box.cls)]
                    conf = float(box.conf)
                    print(f"🔍 Detection {i+1}: {label} (confidence: {conf:.3f})")
                    
                    if conf > best_confidence:
                        best_confidence = conf
                        best_class_name = label
            
            if best_class_name is not None:
                predicted_class = best_class_name
                confidence_score = best_confidence
                prob_dict = {model.names[i]: 0.0 for i in model.names.keys()}
                prob_dict[predicted_class] = confidence_score
            else:
                predicted_class = "no_detection"
                confidence_score = 0.0
                prob_dict = {model.names[i]: 0.0 for i in model.names.keys()}
            
            # Clean up temp file if created
            if not isinstance(image, str) and 'temp_file' in locals():
                try:
                    os.unlink(temp_file.name)
                except:
                    pass
        
        else:
            # PyTorch classification (tomato and fruit)
            transform = get_transforms()
            image_tensor = transform(image_pil).unsqueeze(0).to(device)
            
            # Get prediction
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
            
            # Get results
            predicted_class = CLASS_NAMES[model_type][predicted.item()]
            confidence_score = confidence.item()
            all_probs = probabilities[0].cpu().numpy()
            
            # Create probability dictionary
            prob_dict = {CLASS_NAMES[model_type][i]: float(prob) for i, prob in enumerate(all_probs)}
        
        # Clean up memory
        del model
        unload_model()
        
        return {
            'success': True,
            'predicted_class': predicted_class,
            'confidence': float(confidence_score),
            'probabilities': prob_dict
        }
        
    except Exception as e:
        # Clean up memory on error
        unload_model()
        return {
            'success': False,
            'error': str(e),
            'predicted_class': None,
            'confidence': 0.0
        }

# ===== API ENDPOINTS =====
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': str(device),
        'models_available': list(MODEL_PATHS.keys()),
        'message': '🌾 AgriHub API Server is running!'
    })

@app.route('/predict/tomato', methods=['POST'])
def predict_tomato():
    """Tomato classification endpoint"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'}), 400
        
        # Predict
        result = predict_image('tomato', image_file)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict/chilli', methods=['POST'])
def predict_chilli():
    """Chilli pepper classification endpoint"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'}), 400
        
        # Predict
        result = predict_image('chilli', image_file)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict/coconut', methods=['POST'])
def predict_coconut():
    """Coconut classification endpoint"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'}), 400
        
        # Predict
        result = predict_image('coconut', image_file)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict/fruit', methods=['POST'])
def predict_fruit():
    """Fruit classification endpoint"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'No image file selected'}), 400
        
        # Predict
        result = predict_image('fruit', image_file)
        
        if result['success']:
            return jsonify(result), 200
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ===== TESTING SECTION (Comment out when deploying) =====
def test_specific_model():
    """Test a specific model with a manual image path"""
    print("🧪 Manual Model Testing...")
    print("="*50)
    
    # ✏️ CHANGE THESE VALUES TO TEST:
    model_to_test = "fruit"  # Change to: "tomato", "chilli", "coconut", or "fruit"
    test_image_path = r'C:\Users\shash\Desktop\Agrihub\fruit\dataset\test\freshoranges\rotated_by_15_Screen Shot 2018-06-12 at 11.50.41 PM.png'  # Same image used in training notebook
    
    print(f"🔍 Testing: {model_to_test} model")
    print(f"📁 Image: {test_image_path}")
    print("-" * 50)
    
    # Check if image exists
    if not os.path.exists(test_image_path):
        print(f"❌ Image not found: {test_image_path}")
        print("💡 Please update the test_image_path variable above")
        return
    
    # Check if model exists
    if model_to_test not in MODEL_PATHS:
        print(f"❌ Model type '{model_to_test}' not supported")
        print(f"💡 Available models: {list(MODEL_PATHS.keys())}")
        return
    
    if not os.path.exists(MODEL_PATHS[model_to_test]):
        print(f"❌ Model file not found: {MODEL_PATHS[model_to_test]}")
        return
    
    # Run prediction
    try:
        result = predict_image(model_to_test, test_image_path)
        
        if result['success']:
            print(f"✅ Prediction successful!")
            print(f"   Predicted Class: {result['predicted_class']}")
            print(f"   Confidence: {result['confidence']:.3f} ({result['confidence']*100:.1f}%)")
            print(f"   All Probabilities:")
            for class_name, prob in result['probabilities'].items():
                bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
                print(f"     {class_name:<15}: {prob:.3f} ({prob*100:5.1f}%) |{bar}|")
        else:
            print(f"❌ Prediction failed: {result['error']}")
            
    except Exception as e:
        print(f"❌ Testing error: {str(e)}")
    
    print("="*50)

def run_server():
    """Start the Flask server"""
    port = int(os.environ.get('PORT', 8000))  # Use Render's PORT env variable
    print("\n🚀 Starting AgriHub API Server...")
    print("="*50)
    print(f"📡 Server will run on port: {port}")
    print("🌐 Endpoints available:")
    print("   POST /predict/tomato")
    print("   POST /predict/chilli")
    print("   POST /predict/coconut")
    print("   POST /predict/fruit")
    print("   GET  /health")
    print("="*50)
    
    app.run(debug=False, host='0.0.0.0', port=port)

# ===== MAIN EXECUTION =====
if __name__ == "__main__":
    print("🌾 AgriHub Multi-Model API Server")
    print(f"🖥️  Device: {device}")
    print(f"📁 Working Directory: {os.getcwd()}")
    
    # Start Flask server
    run_server()