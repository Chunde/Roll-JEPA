UNUSED_CAMERA_NAMES = frozenset({"observer_camera", "world_camera1"})
FEATURES_REQUIRING_ALL_CAMERAS = (
    "depth",
    "pointcloud",
    "observer",
    "third_view",
    "mesh_segmentation",
    "actor_segmentation",
)


class UnusedCameraSpeedup:
    def __init__(self, name):
        self.name = name
        self.entity = self

    def set_pose(self, _pose):
        return None

    def __getattr__(self, attribute):
        raise RuntimeError(
            f"Camera {self.name!r} was skipped but a feature requested it. "
            "Enable the corresponding full-camera evaluation path."
        )


class LeanCameraSceneSpeedup:
    def __init__(self, scene, skipped_camera_names):
        self._scene = scene
        self._skipped_camera_names = skipped_camera_names

    def add_camera(self, name, *args, **kwargs):
        if name in self._skipped_camera_names:
            return UnusedCameraSpeedup(name)
        return self._scene.add_camera(name, *args, **kwargs)

    def __getattr__(self, attribute):
        return getattr(self._scene, attribute)


class SelectiveCameraSpeedup:
    def __init__(self, cameras, render_cameras):
        self._cameras = cameras
        self._render_cameras = frozenset(render_cameras)

    def _selected_cameras(self):
        selected = []
        if self._cameras.collect_wrist_camera:
            for name in ("left_camera", "right_camera"):
                if name in self._render_cameras:
                    selected.append((name, getattr(self._cameras, name)))
        for camera, name in zip(
            self._cameras.static_camera_list,
            self._cameras.static_camera_name,
        ):
            if name in self._render_cameras:
                selected.append((name, camera))
        return selected

    def update_picture(self):
        for _, camera in self._selected_cameras():
            camera.take_picture()

    def get_rgba(self):
        result = {}
        for name, camera in self._selected_cameras():
            rgba = camera.get_picture("Color")
            result[name] = {"rgba": (rgba * 255).clip(0, 255).astype("uint8")}
        return result

    def get_rgb(self):
        return {name: {"rgb": data["rgba"][:, :, :3]} for name, data in self.get_rgba().items()}

    def __getattr__(self, attribute):
        return getattr(self._cameras, attribute)


def requires_all_cameras(task_env):
    data_type = getattr(task_env, "data_type", None) or {}
    return any(data_type.get(feature, False) for feature in FEATURES_REQUIRING_ALL_CAMERAS)


def install_camera_speedup(render_cameras, keep_unused_cameras=False):
    from envs._base_task import Base_Task

    if getattr(Base_Task, "_roll_jepa_camera_speedup", False):
        return
    render_cameras = frozenset(render_cameras)
    if not render_cameras:
        raise ValueError("At least one render camera must be selected")
    original_load_camera = Base_Task.load_camera

    def load_camera_with_selection(self, **kwargs):
        if requires_all_cameras(self):
            return original_load_camera(self, **kwargs)
        skipped_camera_names = frozenset() if keep_unused_cameras else UNUSED_CAMERA_NAMES
        original_scene = self.scene
        self.scene = LeanCameraSceneSpeedup(original_scene, skipped_camera_names)
        try:
            result = original_load_camera(self, **kwargs)
            self.cameras = SelectiveCameraSpeedup(self.cameras, render_cameras)
            return result
        finally:
            self.scene = original_scene

    Base_Task.load_camera = load_camera_with_selection
    Base_Task._roll_jepa_camera_speedup = True
