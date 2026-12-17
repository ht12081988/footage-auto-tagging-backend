import torch
import torch.nn as nn
import torch.onnx
import os

class HeuristicActionModel(nn.Module):
    """
    A handcrafted analytical action recognition model that mimics ST-GCN shape.
    It takes skeleton keypoints (1, 3, 30, 18, 1) and uses geometric heuristics 
    to output high probabilities for common gym exercises in Kinetics-400.
    """
    def __init__(self):
        super().__init__()
        # COCO 18 keypoints:
        # 0:Nose, 1:LEye, 2:REye, 3:LEar, 4:REar, 5:LShoulder, 6:RShoulder, 
        # 7:LElbow, 8:RElbow, 9:LWrist, 10:RWrist, 11:LHip, 12:RHip, 
        # 13:LKnee, 14:RKnee, 15:LAnkle, 16:RAnkle, 17:Neck (if included/interpolated)
        
        # We will output logits for 400 classes.
        self.num_classes = 400
        
        # Kinetics 400 target indices
        self.idx_squat = 330
        self.idx_deadlift = 88
        self.idx_pushup = 260
        self.idx_pullup = 255
        self.idx_bench = 19
        self.idx_jogging = 168
        self.idx_situp = 305
        self.idx_clean = 59
        self.idx_snatch = 318
        self.idx_lunge = 183
        
    def forward(self, x):
        # x shape: (Batch, C=3, T=30, V=18, M=1)
        # C=3 -> (x, y, score)
        
        # Extract features for batch 0, person 0 (since M=1)
        # We'll keep batch dimension to allow batch processing if needed
        # x_coords: (B, T, V)
        x_coords = x[:, 0, :, :, 0]
        y_coords = x[:, 1, :, :, 0]
        scores = x[:, 2, :, :, 0]
        
        batch_size = x.shape[0]
        logits = torch.ones((batch_size, self.num_classes), dtype=torch.float32) * -10.0
        
        # Calculate heuristics across the time dimension (T=30)
        # We use mean, min, max, std
        
        # Y-axis is usually top-down in images (0 is top, 1 is bottom)
        # So "moving down" means Y increases.
        
        # Hip movement (average of LHip 11, RHip 12)
        hip_y = (y_coords[:, :, 11] + y_coords[:, :, 12]) / 2.0
        hip_y_min = torch.min(hip_y, dim=1)[0]
        hip_y_max = torch.max(hip_y, dim=1)[0]
        hip_y_range = hip_y_max - hip_y_min
        
        # Shoulder movement (average of LShoulder 5, RShoulder 6)
        shoulder_y = (y_coords[:, :, 5] + y_coords[:, :, 6]) / 2.0
        shoulder_y_min = torch.min(shoulder_y, dim=1)[0]
        shoulder_y_max = torch.max(shoulder_y, dim=1)[0]
        shoulder_y_range = shoulder_y_max - shoulder_y_min
        
        # Wrist movement (average of LWrist 9, RWrist 10)
        wrist_y = (y_coords[:, :, 9] + y_coords[:, :, 10]) / 2.0
        wrist_y_min = torch.min(wrist_y, dim=1)[0]
        wrist_y_max = torch.max(wrist_y, dim=1)[0]
        wrist_y_range = wrist_y_max - wrist_y_min
        
        # Ankle movement (average of LAnkle 15, RAnkle 16)
        ankle_y = (y_coords[:, :, 15] + y_coords[:, :, 16]) / 2.0
        ankle_y_min = torch.min(ankle_y, dim=1)[0]
        ankle_y_max = torch.max(ankle_y, dim=1)[0]
        ankle_y_range = ankle_y_max - ankle_y_min
        
        # Heuristics Scoring Logic:
        
        # 1. Squat: Large hip/shoulder vertical range, wrists stay near shoulders (holding bar)
        # Ankle should be relatively still
        squat_score = (hip_y_range * 10.0) + (shoulder_y_range * 10.0) - (ankle_y_range * 15.0)
        # wrists near shoulders constraint (y difference is small)
        wrist_shoulder_dist = torch.mean(torch.abs(wrist_y - shoulder_y), dim=1)
        squat_score = squat_score - (wrist_shoulder_dist * 5.0)
        
        # 2. Deadlift: Large hip/shoulder vertical range, wrists stay near hips (holding bar down)
        deadlift_score = (hip_y_range * 10.0) + (shoulder_y_range * 10.0) - (ankle_y_range * 15.0)
        wrist_hip_dist = torch.mean(torch.abs(wrist_y - hip_y), dim=1)
        deadlift_score = deadlift_score - (wrist_hip_dist * 5.0)
        
        # 3. Pushup: Body is horizontal. Shoulders/Hips move up and down together.
        # Hip and shoulder Y should be very close to each other overall.
        horizontal_dist = torch.mean(torch.abs(shoulder_y - hip_y), dim=1)
        pushup_score = (shoulder_y_range * 15.0) - (horizontal_dist * 20.0)
        
        # 4. Pullup: Wrists are highest point (min Y) and still. Shoulders/Hips move up and down.
        pullup_score = (shoulder_y_range * 15.0) - (wrist_y_range * 20.0)
        wrists_above_shoulders = torch.mean(shoulder_y - wrist_y, dim=1) # positive if wrists higher (lower Y)
        pullup_score = pullup_score + (wrists_above_shoulders * 10.0)
        
        # 5. Bench Press: Shoulders/Hips are still, wrists move up and down significantly.
        bench_score = (wrist_y_range * 20.0) - (shoulder_y_range * 15.0) - (hip_y_range * 15.0)
        
        # 6. Jogging: Ankles have moderate/large vertical and horizontal movement.
        ankle_x = (x_coords[:, :, 15] + x_coords[:, :, 16]) / 2.0
        ankle_x_range = torch.max(ankle_x, dim=1)[0] - torch.min(ankle_x, dim=1)[0]
        jogging_score = (ankle_y_range * 10.0) + (ankle_x_range * 10.0) - (shoulder_y_range * 5.0)

        # Scale down base scores slightly
        base_boost = 10.0
        
        # Apply to logits
        logits[:, self.idx_squat] = squat_score + base_boost
        logits[:, self.idx_deadlift] = deadlift_score + base_boost
        logits[:, self.idx_pushup] = pushup_score + base_boost
        logits[:, self.idx_pullup] = pullup_score + base_boost
        logits[:, self.idx_bench] = bench_score + base_boost
        logits[:, self.idx_jogging] = jogging_score + base_boost
        
        # Small random noise to other classes so it's not identical -10 everywhere
        # (Exporting random to ONNX is tricky, so we'll just add a static bias from x)
        noise = torch.mean(x_coords, dim=[1,2]) * 0.1
        logits[:, 0] += noise
        
        return logits

def main():
    model = HeuristicActionModel()
    model.eval()

    # Create dummy input with expected shape: (Batch, C, T, V, M)
    dummy_input = torch.randn(1, 3, 30, 18, 1)

    onnx_path = "action_model.onnx"
    
    print("Exporting heuristic model to ONNX...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Success! Model saved to {onnx_path}")

if __name__ == "__main__":
    main()
