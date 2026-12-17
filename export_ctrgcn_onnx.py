import sys
import os
import torch
import torch.onnx

# Add the cloned CTR-GCN repository to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "CTR-GCN"))

# Import the model architecture
try:
    from model.ctrgcn import Model as CTRGCNModel
except ImportError as e:
    print("Could not import CTRGCNModel. Ensure CTR-GCN is cloned in the backend directory.")
    print(e)
    sys.exit(1)

def export_model():
    # Initialize the model with NTU-120 parameters
    # num_class=120, num_point=25, num_person=2, graph='graph.ntu_rgb_d.Graph'
    model_args = {
        'num_class': 120,
        'num_point': 25,
        'num_person': 2,
        'graph': 'graph.ntu_rgb_d.Graph',
        'graph_args': {'labeling_mode': 'spatial'}
    }
    
    print("Initializing CTR-GCN model...")
    model = CTRGCNModel(**model_args)
    
    # Path to downloaded pre-trained weights
    weights_path = os.path.join("pretrained_model", "CTRGCN_NTU120_CSub_joint_84.9", "runs-58-57072.pt")
    if not os.path.exists(weights_path):
        print(f"Weights file not found at {weights_path}. Please run gdown first.")
        sys.exit(1)
        
    print(f"Loading weights from {weights_path}...")
    state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
    
    # If state_dict has a 'model' key (which depends on how they saved it) or if it's direct
    if isinstance(state_dict, dict) and 'model' in state_dict:
        state_dict = state_dict['model']
        
    # Some pre-trained models might have module prefix (e.g., if saved from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    
    # Dummy input: (Batch, Channels, Frames, Joints, Persons) -> (1, 3, 300, 25, 2)
    dummy_input = torch.randn(1, 3, 300, 25, 2)
    onnx_path = "ctrgcn_ntu120.onnx"
    
    print(f"Exporting to {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    print("Export successful!")

if __name__ == "__main__":
    export_model()
