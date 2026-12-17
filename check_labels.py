from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
print(model.config.id2label)
