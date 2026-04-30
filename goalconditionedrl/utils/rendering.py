import numpy as np


def render_state(env, state: np.ndarray, height: int = 64, width: int = 64) -> np.ndarray:
    """
    Render a state using the environment's renderer.

    Args:
        env: OGBench environment
        state: State vector to render
        height: Rendering height in pixels
        width: Rendering width in pixels

    Returns:
        RGB image array of shape (height, width, 3)
    """
    # Store the current state
    if hasattr(env.unwrapped, 'data'):
        # MuJoCo environment - set state directly
        old_state = env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()
        env.unwrapped.data.qpos[:] = state[: len(env.unwrapped.data.qpos)]
        env.unwrapped.data.qvel[:] = state[len(env.unwrapped.data.qpos) :]
        env.unwrapped.forward()
    else:
        # Fallback: assume state is settable via some mechanism
        raise NotImplementedError(
            "State setting not implemented for this environment type"
        )

    # Render the state
    frame = env.render()
    if frame is None:
        raise RuntimeError("Environment render() returned None")

    # Restore old state
    if hasattr(env.unwrapped, 'data'):
        env.unwrapped.data.qpos[:] = old_state[0]
        env.unwrapped.data.qvel[:] = old_state[1]
        env.unwrapped.forward()

    return frame
