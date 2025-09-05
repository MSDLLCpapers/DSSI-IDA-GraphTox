from .vision_transformer import build_vit
from .feature_distillation import build_fd


def build_model(config, is_pretrain=True):
    if is_pretrain:
        model = build_fd(config)
    else:
        model_type = config.MODEL.TYPE
        if model_type == 'vit':
            model = build_vit(config)
        else:
            raise NotImplementedError(f"Unknown fine-tune model: {model_type}")

    return model
