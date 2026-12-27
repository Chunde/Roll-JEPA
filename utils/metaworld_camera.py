"""Camera conventions shared by dataset conversion and policy evaluation."""

from utils.image_preprocess_roll_jepa import resize_rgb

CAMERAS = {"corner": "corner", "behind": "behindGripper", "corner1": "corner2"}
ROTATE_180 = {"corner", "corner1"}


def render_rgb(renderer, data, key, image_size):
    renderer.update_scene(data, camera=CAMERAS[key])
    rgb = renderer.render()
    if key in ROTATE_180:
        rgb = rgb[::-1, ::-1]
    return resize_rgb(rgb, image_size)
