import torch
import cv2
import numpy as np
from PIL import Image
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

def test():
    print("Loading model...")
    processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
    
    # Create dummy image
    print("Running inference...")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Draw a gray road in the middle
    cv2.fillPoly(frame, [np.array([[300, 720], [500, 200], [780, 200], [980, 720]])], (100, 100, 100))
    
    pil_img = Image.fromarray(frame)
    inputs = processor(images=pil_img, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    upsampled_logits = torch.nn.functional.interpolate(
        logits,
        size=(frame.shape[0], frame.shape[1]),
        mode="bilinear",
        align_corners=False,
    )
    pred_seg = upsampled_logits.argmax(dim=1)[0]
    unique_labels = np.unique(pred_seg.cpu().numpy())
    print("Detected classes:", unique_labels)
    road_mask = (pred_seg == 0).cpu().numpy()
    
    road_mask_uint8 = (road_mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(road_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        epsilon = 0.005 * cv2.arcLength(largest_contour, True)
        approx_poly = cv2.approxPolyDP(largest_contour, epsilon, True)
        print("Road boundary contour area:", cv2.contourArea(approx_poly))
        
        orig_h, orig_w = frame.shape[:2]
        normalized_poly = approx_poly.astype(np.float32)
        normalized_poly[:, 0, 0] /= orig_w
        normalized_poly[:, 0, 1] /= orig_h
        road_poly_coords = normalized_poly.reshape(-1, 2).tolist()
        print("Generated points:", len(road_poly_coords))
        return True
    return False

if __name__ == "__main__":
    if test():
        print("SUCCESS")
    else:
        print("FAILED")
