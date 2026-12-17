import os

def rewrite_vector_search():
    file_path = r"e:\Pro\Footage Auto Tagging\backend\vector_search.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # We will replace the VectorSearchService class implementation entirely.
    new_class_impl = """class VectorSearchService:
    _instance = None

    @staticmethod
    def _ensure_safetensors_snapshot(model_id: str) -> None:
        pass # keep same for brevity but actually let's just keep the original

    @staticmethod
    def _local_model_path(model_id: str, required_files: tuple[str, ...]) -> str:
        from pathlib import Path
        cache_name = f"models--{model_id.replace('/', '--')}"
        search_dirs = [
            Path("hf_cache") / "hub" / cache_name / "snapshots",
            Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
        ]
        for snapshots_dir in search_dirs:
            if snapshots_dir.exists():
                snapshots = sorted(
                    [path for path in snapshots_dir.iterdir() if path.is_dir()],
                    key=lambda path: path.stat().st_mtime,
                    reverse=True,
                )
                for snapshot in snapshots:
                    if all((snapshot / filename).exists() for filename in required_files):
                        return str(snapshot)
        return model_id

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(VectorSearchService, cls).__new__(cls)
        return cls._instance
        
    def _load_siglip(self):
        import torch
        from transformers import SiglipProcessor, SiglipModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        siglip_id = "google/siglip-base-patch16-256"
        siglip_path = self._local_model_path(
            siglip_id,
            ("config.json", "model.safetensors", "spiece.model"),
        )
        siglip_local_only = siglip_path != siglip_id
        processor = SiglipProcessor.from_pretrained(
            siglip_path,
            local_files_only=siglip_local_only,
        )
        model = SiglipModel.from_pretrained(
            siglip_path,
            local_files_only=siglip_local_only,
            cache_dir="models"
        ).to(device)
        model.eval()
        return (processor, model, device)

    def _load_paligemma(self):
        import torch
        import os
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
        device = "cuda" if torch.cuda.is_available() else "cpu"
        paligemma_id = "google/paligemma2-3b-mix-448"
        
        load_kwargs = {
            "torch_dtype": torch.float16,
            "cache_dir": "models",
            "token": os.environ.get("HF_TOKEN")
        }
        
        processor = AutoProcessor.from_pretrained(
            paligemma_id,
            cache_dir="models",
            token=os.environ.get("HF_TOKEN")
        )
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            paligemma_id,
            **load_kwargs
        ).to(device)
        model.eval()
        return (processor, model, device)

    def generate_caption(self, image) -> str:
        try:
            import torch
            from model_manager import model_manager
            processor, model, device = model_manager.get_model("paligemma", self._load_paligemma, required_vram_mb=3500)
            prompt = "<image>caption en"
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=50)
            decoded = processor.decode(outputs[0], skip_special_tokens=True)
            clean_prompt = "caption en"
            if decoded.startswith(clean_prompt):
                decoded = decoded[len(clean_prompt):].strip()
            return decoded
        except Exception as e:
            print(f"[PaliGemma] Caption generation error: {e}")
            return ""

    def detect_objects(self, image, targets: list[str]) -> list[dict]:
        if not targets:
            return []
        try:
            import torch
            import re
            from model_manager import model_manager
            processor, model, device = model_manager.get_model("paligemma", self._load_paligemma, required_vram_mb=3500)
            target_str = " ; ".join(targets)
            prompt = f"<image>detect {target_str}"
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=100)
            
            decoded = processor.decode(outputs[0], skip_special_tokens=False)
            pattern = re.compile(r"(?:<loc(\d{4})>){4}\\s*([^;<]+)")
            detections = []
            
            matches = pattern.finditer(decoded)
            for match in matches:
                locs_str = match.group(0)
                locs = re.findall(r"<loc(\d{4})>", locs_str)
                if len(locs) == 4:
                    ymin, xmin, ymax, xmax = [int(l)/1024.0 for l in locs]
                    label = match.group(2).strip()
                    if label in targets:
                        detections.append({
                            "label": label,
                            "box": [xmin, ymin, xmax, ymax]
                        })
            return detections
        except Exception as e:
            print(f"[PaliGemma] Zero-Shot detection error: {e}")
            return []

    def get_image_embedding(self, image) -> list:
        import torch
        from model_manager import model_manager
        processor, model, device = model_manager.get_model("siglip", self._load_siglip, required_vram_mb=400)
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.get_image_features(**inputs)
            if hasattr(output, "pooler_output"):
                output = output.pooler_output
            elif hasattr(output, "last_hidden_state"):
                output = output.last_hidden_state.mean(dim=1)
            features = output / output.norm(p=2, dim=-1, keepdim=True)
        return features[0].cpu().tolist()

    def get_text_embedding(self, text: str) -> list:
        import torch
        from model_manager import model_manager
        processor, model, device = model_manager.get_model("siglip", self._load_siglip, required_vram_mb=400)
        inputs = processor(text=[text], padding="max_length", return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.get_text_features(**inputs)
            if hasattr(output, "pooler_output"):
                output = output.pooler_output
            elif hasattr(output, "last_hidden_state"):
                output = output.last_hidden_state.mean(dim=1)
            features = output / output.norm(p=2, dim=-1, keepdim=True)
        return features[0].cpu().tolist()
"""
    
    # We will slice everything after _ensure_safetensors_snapshot up to the end
    import re
    # Find start of __new__
    new_idx = content.find("    def __new__(cls):")
    # We'll just construct the new file
    header = content[:new_idx]
    
    # Actually, we need to inject _load_siglip, _load_paligemma and replace the methods
    # So I'll just write it manually via replacement string
    
    with open("rewrite_temp.py", "w", encoding="utf-8") as f:
        f.write(header + new_class_impl[new_class_impl.find("    def __new__(cls):"):] + "\\n\\nvector_service = VectorSearchService()\\n")

if __name__ == '__main__':
    rewrite_vector_search()
