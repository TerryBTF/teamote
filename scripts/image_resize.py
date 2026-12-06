"""The one image resize shared by dataset conversion (resize_dataset.py) and the robot client (run_remote_policy.py)."""
from PIL import Image


def resize_image(rgb: Image.Image, size: int) -> Image.Image:
    """Square resize with PIL's antialiased bilinear filter; identity when already size x size."""
    if rgb.size == (size, size):
        return rgb
    return rgb.resize((size, size), Image.Resampling.BILINEAR)
