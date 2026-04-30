"""
Probe OGBench environment state structure.

This script instantiates different OGBench tasks and prints observation/goal structure,
helping map state indices to semantic meanings for template labeler development.
"""
import ogbench
import numpy as np


def probe_task(task_name: str, num_samples: int = 1):
    """Probe a single task."""
    print(f"\n{'='*60}")
    print(f"Task: {task_name}")
    print(f"{'='*60}")

    try:
        env, train_dataset, val_dataset = ogbench.make_env_and_datasets(task_name)
    except Exception as e:
        print(f"Error loading task: {e}")
        return

    # Get observation space info
    print(f"\nObservation Space:")
    print(f"  Type: {type(env.observation_space)}")
    print(f"  Shape: {env.observation_space.shape}")
    print(f"  Dtype: {env.observation_space.dtype}")

    # Get action space info
    print(f"\nAction Space:")
    print(f"  Type: {type(env.action_space)}")
    print(f"  Shape: {env.action_space.shape}")
    print(f"  Dtype: {env.action_space.dtype}")

    # Test reset and sample goals
    print(f"\nGoal States (task_id=1..5):")
    goal_states = []
    for task_id in range(1, 6):
        try:
            obs, info = env.reset(
                options=dict(
                    task_id=task_id,
                    render_goal=True,
                )
            )
            goal = info.get("goal")
            goal_rendered = info.get("goal_rendered")

            print(f"\n  Task ID {task_id}:")
            print(f"    Observation shape: {obs.shape}")
            print(f"    Observation sample: {obs[:5]}...")
            print(f"    Goal shape: {goal.shape if goal is not None else 'None'}")
            if goal is not None:
                print(f"    Goal sample: {goal[:5]}...")
            print(f"    Goal rendered: {goal_rendered.shape if goal_rendered is not None else 'None'}")

            goal_states.append(goal)
        except Exception as e:
            print(f"    Error: {e}")

    # Get dataset structure
    print(f"\nDataset Structure:")
    print(f"  Train dataset size: {len(train_dataset)}")
    print(f"  Val dataset size: {len(val_dataset)}")

    if len(train_dataset) > 0:
        sample = train_dataset[0]
        print(f"  Sample keys: {sample.keys() if isinstance(sample, dict) else 'array'}")
        if isinstance(sample, dict):
            for key, value in sample.items():
                if hasattr(value, "shape"):
                    print(f"    {key}: shape {value.shape}")
                else:
                    print(f"    {key}: type {type(value)}")


def main():
    """Probe several representative tasks."""
    tasks = [
        "cube-single-play-v0",
        "scene-play-v0",
        "puzzle-3x3-play-v0",
    ]

    for task in tasks:
        probe_task(task)

    print(f"\n{'='*60}")
    print("Probing complete. Use outputs to map state indices for template labelers.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
