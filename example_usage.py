"""
Example usage of language-augmented OGBench environment.

This example demonstrates:
1. Creating a mock environment (since real OGBench datasets may not be available)
2. Using template-based language labeling
3. Using the OGBenchWrapper with different observation modalities
"""
import numpy as np
import gymnasium as gym
from goalconditionedrl.envs import OGBenchWrapper
from goalconditionedrl.language.templates.cube import CubeTemplateLabeler
from goalconditionedrl.language.templates.scene import SceneTemplateLabeler


class MockOGBenchEnv(gym.Env):
    """Mock OGBench environment for demonstration."""

    def __init__(self, task_name: str = "cube-single-navigate-v0"):
        self.task_name = task_name
        self.observation_space = gym.spaces.Box(
            low=-1, high=1, shape=(15,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(3,), dtype=np.float32
        )
        self.episode_length = 0
        self.max_episode_length = 100

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_length = 0
        options = options or {}
        task_id = options.get("task_id", 1)

        obs = np.random.randn(15).astype(np.float32)
        info = {
            "goal": np.random.randn(15).astype(np.float32),
            "goal_rendered": np.ones((64, 64, 3), dtype=np.uint8) * 128,
            "task_id": task_id,
        }
        return obs, info

    def step(self, action):
        self.episode_length += 1
        obs = np.random.randn(15).astype(np.float32)
        reward = 0.0
        terminated = self.episode_length >= self.max_episode_length
        truncated = False
        info = {"goal": np.random.randn(15).astype(np.float32)}
        return obs, reward, terminated, truncated, info

    def render(self):
        return np.ones((64, 64, 3), dtype=np.uint8) * 100


def example_1_template_labeling():
    """Example 1: Use template-based language labeling."""
    print("=" * 60)
    print("Example 1: Template-Based Language Labeling")
    print("=" * 60)

    env = MockOGBenchEnv("cube-single-play-v0")
    labeler = CubeTemplateLabeler(template_type="navigate")
    env = OGBenchWrapper(env, obs_type="state", language_labeler=labeler)

    obs, info = env.reset(options=dict(task_id=1))
    print(f"Environment: cube-single-play-v0")
    print(f"Observation shape: {obs.shape}")
    print(f"Language goal: {info.get('language_goal')}")

    # Take a few steps
    for i in range(3):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"\nStep {i+1}:")
        print(f"  Language goal: {info.get('language_goal')}")

    print()


def example_2_observation_modalities():
    """Example 2: Different observation modalities."""
    print("=" * 60)
    print("Example 2: Observation Modalities")
    print("=" * 60)

    labeler = CubeTemplateLabeler()

    # State-only
    env = MockOGBenchEnv()
    env = OGBenchWrapper(env, obs_type="state", language_labeler=labeler)
    obs, info = env.reset()
    print(f"obs_type='state':")
    print(f"  Observation type: {type(obs)}")
    print(f"  Observation shape: {obs.shape}")

    # Pixels-only
    env = MockOGBenchEnv()
    env = OGBenchWrapper(env, obs_type="pixels", language_labeler=labeler)
    obs, info = env.reset()
    print(f"\nobs_type='pixels':")
    print(f"  Observation type: {type(obs)}")
    print(f"  Observation shape: {obs.shape}")

    # Both modalities
    env = MockOGBenchEnv()
    env = OGBenchWrapper(env, obs_type="both", language_labeler=labeler)
    obs, info = env.reset()
    print(f"\nobs_type='both':")
    print(f"  Observation type: {type(obs)}")
    print(f"  Keys: {obs.keys()}")
    print(f"  State shape: {obs['state'].shape}")
    print(f"  Pixels shape: {obs['pixels'].shape}")
    print(f"  Language goal: {info.get('language_goal')}")

    print()


def example_3_scene_tasks():
    """Example 3: Scene manipulation with templates."""
    print("=" * 60)
    print("Example 3: Scene Task Templates")
    print("=" * 60)

    env = MockOGBenchEnv("scene-play-v0")

    # Try different scene task types
    for task_type in ["open", "close", "press", "grasp", "push"]:
        labeler = SceneTemplateLabeler(task_type=task_type)
        wrapped_env = OGBenchWrapper(env, language_labeler=labeler)
        obs, info = wrapped_env.reset()
        print(f"{task_type:10s}: {info.get('language_goal')}")

    print()


def example_4_without_labeler():
    """Example 4: Using wrapper without language labeler."""
    print("=" * 60)
    print("Example 4: Wrapper Without Language Labeler")
    print("=" * 60)

    env = MockOGBenchEnv()
    env = OGBenchWrapper(env, obs_type="state", language_labeler=None)

    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Has language_goal: {'language_goal' in info}")
    print(f"Info keys: {list(info.keys())}")

    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Language-Augmented OGBench Examples")
    print("=" * 60 + "\n")

    example_1_template_labeling()
    example_2_observation_modalities()
    example_3_scene_tasks()
    example_4_without_labeler()

    print("=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download real OGBench datasets:")
    print("   uv run -m goalconditionedrl.scripts.download_datasets")
    print("\n2. Probe the state structure:")
    print("   uv run -m goalconditionedrl.scripts.probe_obs_space")
    print("\n3. Augment datasets with language labels:")
    print("   uv run -m goalconditionedrl.datasets.augment \\")
    print("     --task cube-single-navigate-v0 \\")
    print("     --labeler template")


if __name__ == "__main__":
    main()
