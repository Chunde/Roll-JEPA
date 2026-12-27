"""The Meta-World V3 reset and camera protocol depends on this simulator stack."""

from importlib.metadata import version


def check_versions():
    required = {"metaworld": "3.1.1", "mujoco": "3.3.0", "gymnasium": "1.3.0"}
    for package, expected in required.items():
        installed = version(package)
        if installed != expected:
            raise RuntimeError(f"MT50 requires {package}=={expected}, found {installed}")


def configure_env(env):
    # Direct V3 construction avoids drawing a different task pool in each process.
    env._set_task_called = True
    env._freeze_rand_vec = False
    env.__dict__.pop("sawyer_observation_space", None)
    env._partially_observable = False
