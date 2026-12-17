import os

def rewrite_x3d_classifier():
    file_path = r"e:\Pro\Footage Auto Tagging\backend\x3d_classifier.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Remove global model instantiation
    content = content.replace("print(f\"[X3D] Loading X3D-S model on {device}...\")", "")
    content = content.replace("model = torch.hub.load('facebookresearch/pytorchvideo', 'x3d_s', pretrained=True)", "")
    content = content.replace("model = model.to(device)", "")
    content = content.replace("model.eval()", "")

    # Add load_x3d function
    load_func = """
def _load_x3d():
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[X3D] Instantiating X3D-S model on {device}...")
    model = torch.hub.load('facebookresearch/pytorchvideo', 'x3d_s', pretrained=True)
    model = model.to(device)
    model.eval()
    return model
"""
    content = content.replace("device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')", "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n" + load_func)

    # In classify_action_x3d, fetch the model from model_manager
    old_classify = "def classify_action_x3d(video_frames, target_tags=None, threshold=0.1):"
    new_classify = """def classify_action_x3d(video_frames, target_tags=None, threshold=0.1):
    from model_manager import model_manager
    model = model_manager.get_model("x3d_s", _load_x3d, required_vram_mb=300)"""
    content = content.replace(old_classify, new_classify)

    with open("rewrite_temp_x3d.py", "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == '__main__':
    rewrite_x3d_classifier()
