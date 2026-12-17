import torch
import gc
from collections import OrderedDict

class ModelManager:
    def __init__(self, min_free_vram_mb=300):
        """
        min_free_vram_mb: The absolute minimum amount of free VRAM we want to keep available 
                          as a buffer to prevent sudden PyTorch OOM crashes during inference.
        """
        self.min_free_vram_mb = min_free_vram_mb
        # OrderedDict acts as an LRU cache. 
        # Keys are model IDs, values are model objects.
        # The end of the dict is the most recently used.
        self.models = OrderedDict()
    
    def _get_free_vram_mb(self):
        if not torch.cuda.is_available():
            return 999999 # CPU mode, infinite memory
        free, total = torch.cuda.mem_get_info()
        return free / (1024 * 1024)

    def _evict_oldest(self):
        if not self.models:
            return False
        # Pop the first item (least recently used)
        model_id, model_obj = self.models.popitem(last=False)
        print(f"[ModelManager] Evicting model '{model_id}' to free VRAM.")
        del model_obj
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def get_model(self, model_id: str, loader_func, required_vram_mb: int = 500):
        """
        Retrieves a model from the cache, or loads it if it isn't cached.
        If VRAM is insufficient, it evicts older models until there is enough space.
        """
        # 1. If already loaded, move to end to mark as most recently used
        if model_id in self.models:
            # Pop and reinsert at the end
            model = self.models.pop(model_id)
            self.models[model_id] = model
            return model
            
        # 2. Before loading, check if we have enough VRAM
        if torch.cuda.is_available():
            while self._get_free_vram_mb() < (self.min_free_vram_mb + required_vram_mb):
                # Need to evict
                success = self._evict_oldest()
                if not success:
                    print(f"[ModelManager] WARNING: Cannot free enough VRAM for {model_id}! Proceeding anyway, but OOM crash is highly likely.")
                    break
                    
        # 3. Load the model
        print(f"[ModelManager] Loading model '{model_id}' into VRAM...")
        model = loader_func()
        self.models[model_id] = model
        return model

    def evict_all(self):
        """Forcefully flush all models from VRAM."""
        keys = list(self.models.keys())
        for k in keys:
            del self.models[k]
        self.models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ModelManager] Flushed all models from VRAM.")

# Global singleton to be used across the app
model_manager = ModelManager(min_free_vram_mb=300)
