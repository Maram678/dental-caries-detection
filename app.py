import os
from flask import Flask, request, render_template, send_file
import cv2
import numpy as np
import io
import sys
import pathlib
import platform
import gc

# Initialize torch only when needed
torch = None

def init_torch():
    global torch
    if torch is None:
        print("Initializing PyTorch...")
        try:
            import torch
            print(f"PyTorch version: {torch.__version__}")
            # Clear memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("PyTorch initialized successfully")
        except Exception as e:
            print(f"Error initializing PyTorch: {str(e)}")
            raise

# Fix for loading models saved on Linux
if platform.system() == 'Windows':
    temp_default = pathlib.WindowsPath
    pathlib.PosixPath = pathlib.WindowsPath

# Add YOLOv5 to path
YOLOV5_PATH = os.path.join(os.getcwd(), 'yolov5')
if not os.path.exists(YOLOV5_PATH):
    os.system('git clone https://github.com/ultralytics/yolov5.git')
sys.path.append(YOLOV5_PATH)

# Import YOLOv5 modules
from models.common import AutoShape
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_boxes, check_img_size
from utils.augmentations import letterbox
from utils.torch_utils import select_device

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Set image size
img_size = 416  # Same as training size

# Initialize variables
model = None
device = None
stride = 32
img_size = 416

def init_model():
    global model, device, stride, img_size, torch
    
    print("\nInitializing model...")
    try:
        # Initialize torch if needed
        init_torch()
        
        print("Importing YOLOv5 utilities...")
        from utils.torch_utils import select_device
        from models.experimental import attempt_load
        from utils.general import check_img_size
        
        # Initialize model
        print("Selecting device...")
        device = select_device('')  # Use CPU
        
        print("Loading model weights...")
        weights = 'best (1).pt'
        if not os.path.exists(weights):
            print(f"Error: Model weights file '{weights}' not found!")
            raise FileNotFoundError(f"Model weights file '{weights}' not found")
            
        model = attempt_load(weights, device=device)
        model.to(device).eval()
        
        # Get model info
        print("Getting model info...")
        stride = int(model.stride.max())  # model stride
        img_size = check_img_size(img_size, s=stride)  # check img_size
        
        # Get names
        names = model.module.names if hasattr(model, 'module') else model.names
        
        print(f"Model loaded successfully:")
        print(f"- Image size: {img_size}")
        print(f"- Stride: {stride}")
        print(f"- Class names: {names}")
        
        # Clear memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    except Exception as e:
        print(f"Error initializing model: {str(e)}")
        import traceback
        print(f"Full error traceback:\n{traceback.format_exc()}")
        model = None
        raise

def detect_caries(image_path):
    global model, torch
    
    print(f"\nProcessing image: {image_path}")
    
    try:
        # Initialize model if needed
        if model is None:
            print("Model not initialized, initializing now...")
            init_model()
            if model is None:
                raise ValueError("Model failed to initialize properly")
                
        # Read original image
        print(f"Reading image from: {image_path}")
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise ValueError(f"Could not read image from {image_path}")
            
        height, width = original_img.shape[:2]
        print(f"Original image size: {width}x{height}")
        
        # Convert BGR to RGB
        original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Prepare image for model using letterbox
        img = letterbox(original_img_rgb, img_size, stride=stride, auto=True)[0]
        
        # Convert to CHW format and normalize
        img = img.transpose((2, 0, 1))  # HWC to CHW
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(device)
        img = img.float()
        img /= 255.0
        if len(img.shape) == 3:
            img = img[None]
        
        print(f"Input tensor shape: {img.shape}")
        
        # Run inference
        output_img = original_img.copy()
        with torch.no_grad():
            # Forward pass
            print("Running model inference...")
            pred = model(img, augment=False)[0]
            
            # Use NMS parameters specifically for caries detection
            pred = non_max_suppression(
                pred,
                conf_thres=0.1,    # Match Kaggle confidence threshold
                iou_thres=0.45,    # Standard IoU threshold
                classes=[0],      # Only detect caries class
                agnostic=False,    # Standard NMS
                max_det=1000       # Maximum detections per image
            )
            
            # Process detections
            for i, det in enumerate(pred):  # per image
                print(f"Number of detections: {len(det)}")
                if len(det):
                    # Rescale boxes from img_size to original_img size
                    det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], original_img.shape).round()
                    
                    # Convert back to BGR for OpenCV operations
                    output_img = cv2.cvtColor(original_img_rgb, cv2.COLOR_RGB2BGR)
                    
                    # Create overlay for all detections
                    overlay = output_img.copy()
                    
                    # Print results and draw boxes
                    for *xyxy, conf, cls in det:
                        print(f"Detection: box={[int(x.item()) for x in xyxy]}, confidence={conf:.3f}, class={int(cls)}")
                        
                        # Draw filled box
                        c1, c2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                        # Create a mask for the detected area
                        mask = np.zeros_like(output_img)
                        cv2.rectangle(mask, c1, c2, (0, 0, 255), -1)  # Fill with red
                        
                        # Apply the mask with transparency
                        alpha = 0.2  # Transparency level (0.2 = 20% opacity)
                        output_img = cv2.addWeighted(output_img, 1, mask, alpha, 0)
                    
                    # No need for transparency overlay as we're matching Kaggle's style
        
        # Save image with boxes
        output_path = os.path.join(RESULT_FOLDER, os.path.basename(image_path))
        print(f"Saving output image to: {output_path}")
        cv2.imwrite(output_path, output_img)
        
        # Verify the file was saved
        if not os.path.exists(output_path):
            raise ValueError(f"Failed to save output image to {output_path}")
            
        print("Detection completed successfully")
        return output_path
        
    except Exception as e:
        import traceback
        print(f"Error in detect_caries: {str(e)}")
        print(f"Traceback:\n{traceback.format_exc()}")
        return None
    finally:
        # Clean up CUDA memory
        if torch and hasattr(torch, 'cuda'):
            torch.cuda.empty_cache()

def apply_overlay(image_path, boxes_path):
    try:
        # Read original image
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise ValueError("Could not read image")
        
        # Create overlay
        overlay = original_img.copy()
        
        # Read boxes from txt file
        with open(boxes_path, 'r') as f:
            for line in f:
                x1, y1, x2, y2 = map(int, line.strip().split(','))
                # Fill detection area with red color in overlay
                overlay[y1:y2, x1:x2] = (0, 0, 255)
        
        # Blend the overlay with original image
        alpha = 0.2  # Transparency factor
        output_img = cv2.addWeighted(overlay, alpha, original_img, 1 - alpha, 0)
        
        return output_img
        
    except Exception as e:
        print(f"Error in apply_overlay: {str(e)}")
        return None

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file uploaded', 400
    
    file = request.files['file']
    if file.filename == '':
        return 'No file selected', 400
    
    try:
        # Save uploaded file
        input_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(input_path)
        print(f"Saved uploaded file to: {input_path}")
        
        # Detect caries and draw boxes
        print(f"Starting caries detection...")
        output_path = detect_caries(input_path)
        if output_path is None:
            print("Detection failed - output_path is None")
            return 'Error processing image', 500
        print(f"Detection complete. Output saved to: {output_path}")
        
        # Return processed image
        print("Sending processed image back to client...")
        with open(output_path, 'rb') as f:
            return send_file(
                io.BytesIO(f.read()),
                mimetype='image/jpeg',
                as_attachment=False
            )
    except Exception as e:
        print(f"Error in predict(): {str(e)}")
        import traceback
        print(f"Full error traceback:\n{traceback.format_exc()}")
        return f'Error processing image: {str(e)}', 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
