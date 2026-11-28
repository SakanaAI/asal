"""Saved-state displays. Keep rotation scoring distinct from genome screenshots.

No simulator or Torch import: these functions can run in either scoring environment.
"""
import numpy as np
from PIL import Image

ROTATION_RGB = "energy_infrastructure_rotation_max_v1"
GENOME_RGB = "energy_infrastructure_genome_minmax_v1"


def state_array(state):
    return state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)


def rotation_values(state):
    """Historical scoring values, including its original float32 epsilon."""
    cells = state_array(state)[0]
    return np.stack([cells[k] / (cells[k].max() + np.float32(1e-8))
                     for k in (0, 1, 12)], axis=-1).transpose(1, 0, 2)


def rgb_image(values):
    return Image.fromarray(np.clip(values * 255, 0, 255).astype(np.uint8))


def render_rotation_rgb(state):
    return rgb_image(rotation_values(state))


def render_genome_rgb(state, genome_display=None):
    """Headless screenshot display; optional copied display plane, never an ID edit."""
    cells = state_array(state)[0]
    planes = (cells[0], cells[1], cells[13] if genome_display is None else genome_display)
    values = [(p - p.min()) / (p.max() - p.min()) if p.max() > p.min()
              else np.zeros_like(p) for p in planes]
    return rgb_image(np.stack(values, axis=-1).transpose(1, 0, 2))


def scoring_image(image):
    return image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)


def renderer_metadata(name, shape):
    """Describe the RGB image before model-specific normalization/tokenization.

    shape is the substrate's (width/x, height/y), not an image array shape.
    """
    if name not in (ROTATION_RGB, GENOME_RGB):
        raise ValueError(f"Unknown RGB renderer: {name}")
    rotation = name == ROTATION_RGB
    return {
        "name": name,
        "channels_rgb": [0, 1, 12 if rotation else 13],
        "channel_names_rgb": ["energy", "infrastructure", "rotation" if rotation else "genome_id"],
        "normalization": "p / (max(p) + float32(1e-8))" if rotation else
                         "(p - min(p)) / (max(p) - min(p)); constant plane -> zero",
        "normalization_scope": "each full spatial channel independently, per frame, including empty cells",
        "quantization": "clip(values * 255, 0, 255).astype(uint8), truncating",
        "orientation": "state[batch, channel, x, y] -> image[row=y, column=x, RGB]",
        "source_dimensions_wh": [int(shape[0]), int(shape[1])],
        "model_input_dimensions_wh": [224, 224],
        "resize": "Pillow RGB LANCZOS, no overlays; before model processor",
    }
