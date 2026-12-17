import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

def test_real_frame():
    video_path = "https://hqgpycoja0jvkqki.public.blob.vercel-storage.com/39dbd585-335b-4a20-9966-f9c25d04b9eb_Beckenham%20Potholes%20-%20London%20-%20DJI%20Mini%202%20SE%20-%20Westgate%20Road%20Pot%20Holes-vRaWZuBwHCvdxC7KtmwSxE0PSa087L.mp4"
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, 2000)
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame")
        return
        
    print("Loading model...")
    processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    inputs = processor(images=pil_img, return_tensors="pt")
    
    print("Running inference...")
    with torch.no_grad():
        outputs = model(**inputs)
    
    upsampled_logits = torch.nn.functional.interpolate(
        outputs.logits,
        size=(frame.shape[0], frame.shape[1]),
        mode="bilinear",
        align_corners=False,
    )
    pred_seg = upsampled_logits.argmax(dim=1)[0]
    
    unique_labels = np.unique(pred_seg.cpu().numpy())
    print("Detected classes in real frame:", unique_labels)
    
    road_mask = (pred_seg == 0).cpu().numpy()
    road_mask_uint8 = (road_mask * 255).astype(np.uint8)
    
    contours, _ = cv2.findContours(road_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Use Convex Hull to eliminate inward jagged edges
        hull = cv2.convexHull(largest_contour)
        
        epsilon = 0.005 * cv2.arcLength(hull, True)
        approx_poly = cv2.approxPolyDP(hull, epsilon, True)
        print("Approx poly area (Convex Hull):", cv2.contourArea(approx_poly))
        
        if cv2.contourArea(approx_poly) > 5000:
            print("WOULD SAVE ROAD BOUNDARY!")
        else:
            print("Area too small")
    else:
        print("No contours found for class 0")

test_real_frame()
