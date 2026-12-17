import os
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("HF_HOME", os.path.abspath("hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from transformers import SiglipProcessor, SiglipModel, AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
import torch
from PIL import Image
from pathlib import Path

class VectorSearchService:
    _instance = None

    @staticmethod
    def _ensure_safetensors_snapshot(model_id: str) -> None:
        """
        Hugging Face cache snapshots might have model.safetensors in one snapshot
        and config.json/vocab.txt in another snapshot. To avoid the torch.load
        vulnerability error under older torch versions, we dynamically copy/link
        the metadata files to the safetensors snapshot so it can be loaded fully using safetensors.
        """
        log_file = Path("sync_debug.log")
        try:
            with open(log_file, "a") as log:
                log.write(f"\n--- SYNC START for {model_id} ---\n")
                cache_name = f"models--{model_id.replace('/', '--')}"
                search_dirs = [
                    Path("hf_cache") / "hub" / cache_name / "snapshots",
                    Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
                ]
                for snapshots_dir in search_dirs:
                    log.write(f"Checking snapshots_dir: {snapshots_dir} (exists={snapshots_dir.exists()})\n")
                    if not snapshots_dir.exists():
                        continue
                    
                    snapshots = [path for path in snapshots_dir.iterdir() if path.is_dir()]
                    log.write(f"Found snapshots: {[s.name for s in snapshots]}\n")
                    if not snapshots:
                        continue
                        
                    safetensors_snapshot = None
                    metadata_snapshot = None
                    
                    for snapshot in snapshots:
                        has_safetensors = (snapshot / "model.safetensors").exists()
                        has_config = (snapshot / "config.json").exists()
                        has_vocab = (snapshot / "vocab.txt").exists()
                        log.write(f"Snapshot: {snapshot.name} | has_safetensors={has_safetensors} | has_config={has_config} | has_vocab={has_vocab}\n")
                        
                        if has_safetensors:
                            safetensors_snapshot = snapshot
                        if has_config and has_vocab:
                            metadata_snapshot = snapshot
                            
                    log.write(f"safetensors_snapshot: {safetensors_snapshot.name if safetensors_snapshot else 'None'}\n")
                    log.write(f"metadata_snapshot: {metadata_snapshot.name if metadata_snapshot else 'None'}\n")
                    
                    if safetensors_snapshot and metadata_snapshot and safetensors_snapshot != metadata_snapshot:
                        files_to_copy = [
                            "config.json", 
                            "preprocessor_config.json", 
                            "tokenizer.json", 
                            "tokenizer_config.json", 
                            "vocab.txt", 
                            "special_tokens_map.json"
                        ]
                        import shutil
                        for filename in files_to_copy:
                            src = metadata_snapshot / filename
                            dst = safetensors_snapshot / filename
                            log.write(f"Checking file to copy: {filename} | src_exists={src.exists()} | dst_exists={dst.exists()}\n")
                            if src.exists() and not dst.exists():
                                try:
                                    shutil.copy2(src, dst)
                                    log.write(f"Copied {filename} to {safetensors_snapshot.name}\n")
                                    print(f"[BLIP Sync] Copied {filename} to safetensors snapshot.")
                                except Exception as e:
                                    log.write(f"Failed to copy {filename}: {e}\n")
                                    print(f"[BLIP Sync] Failed to copy {filename}: {e}")
        except Exception as e:
            print(f"[BLIP Sync] Sync execution error: {e}")

    @staticmethod
    def _local_model_path(model_id: str, required_files: tuple[str, ...]) -> str:
        cache_name = f"models--{model_id.replace('/', '--')}"
        # Search both the new E-drive cache (hf_cache) and standard C-drive cache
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
        from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, BitsAndBytesConfig
        device = "cuda" if torch.cuda.is_available() else "cpu"
        paligemma_id = "google/paligemma2-3b-mix-448"
        
        # 4-bit quantization to fit inside 6GB VRAM (takes ~2.2GB instead of ~6.5GB)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
        
        load_kwargs = {
            "quantization_config": quantization_config,
            "device_map": "auto",  # Automatically routes to GPU (cuda:0)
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
        )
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
            pattern = re.compile(r"(?:<loc(\d{4})>){4}\s*([^;<]+)")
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


vector_service = VectorSearchService()