# Goal-Conditioned RL with Language Instructions

Language instruction augmentation for OGBench, enabling language-conditioned RL research. This project augments OGBench tasks with procedurally generated and VLM-based language descriptions.

## Installation

### Prerequisites
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (fast Python package manager)

### Install uv
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or via pip
pip install uv
```

### Setup Project

```bash
# Clone and enter repository
cd GoalConditionedRL

# Install dependencies
uv sync

# (Optional) Install VLM dependencies for language labeling with LLaVA
uv sync --extra vlm
```

## Quick Start

### 1. Download Datasets

```bash
# Download cube tasks (default)
uv run -m goalconditionedrl.scripts.download_datasets

# Download specific category
uv run -m goalconditionedrl.scripts.download_datasets --category humanoid

# Download all available datasets
uv run -m goalconditionedrl.scripts.download_datasets --category all

# Custom save directory
uv run -m goalconditionedrl.scripts.download_datasets --dataset-dir ./data/ogbench
```

### 2. Probe Environment Structure

Understand observation/goal shapes and indices:

```bash
uv run -m goalconditionedrl.scripts.probe_obs_space
```

This prints:
- Observation space dimensions
- Goal state structure
- Sample values for 5 evaluation tasks

### 3. Use Language-Augmented Environment

```python
import ogbench
from goalconditionedrl.envs import OGBenchWrapper
from goalconditionedrl.language.templates.cube import CubeTemplateLabeler

# Create environment
env, _, _ = ogbench.make_env_and_datasets('cube-single-navigate-v0')

# Wrap with language augmentation
labeler = CubeTemplateLabeler()
env = OGBenchWrapper(env, obs_type='state', language_labeler=labeler)

# Use as normal
obs, info = env.reset(options=dict(task_id=1))
print(info['language_goal'])  # e.g., "Move the red cube to the target position"

obs, reward, terminated, truncated, info = env.step(action)
print(info['language_goal'])
```

### 4. Augment Dataset with Language Labels

```bash
# Template-based labeling (fast, rule-based)
uv run -m goalconditionedrl.datasets.augment \
  --task cube-single-navigate-v0 \
  --labeler template \
  --output ./data/augmented

# VLM-based labeling (slow, high-quality)
uv run -m goalconditionedrl.datasets.augment \
  --task humanoidmaze-medium-navigate-v0 \
  --labeler vlm \
  --output ./data/augmented \
  --device cuda
```

## Project Structure

```
goalconditionedrl/
├── envs/
│   └── ogbench_wrapper.py          # Gymnasium wrapper with language augmentation
├── language/
│   ├── base.py                     # Abstract LanguageLabeler interface
│   ├── templates/
│   │   ├── cube.py                 # Procedural templates for cube tasks
│   │   └── scene.py                # Procedural templates for scene manipulation
│   └── vlm/
│       ├── __init__.py
│       └── llava_labeler.py        # LLaVA-1.5-7B VLM labeling (4-bit quantized)
├── datasets/
│   └── augment.py                  # Offline dataset augmentation script
├── utils/
│   └── rendering.py                # MuJoCo state rendering for VLM input
└── scripts/
    ├── download_datasets.py        # Download OGBench datasets
    └── probe_obs_space.py          # Explore environment structure
```

## Architecture

### Two-Phase Language Annotation

**Phase 1: Procedural Templates** (Fast, rule-based)
- Parse goal state using known oracle indices
- Generate templated descriptions (e.g., "Move red cube to target")
- Used as sanity check before VLM phase

**Phase 2: VLM Labeling** (Slow, high-quality)
- Render current and goal states as RGB images
- Query LLaVA-1.5-7B to describe required actions
- Enriches dataset with natural language instructions

### Observation Modalities

The wrapper supports three observation types via `obs_type` parameter:

- **`'state'`**: Oracle state vector only (default)
- **`'pixels'`**: Rendered RGB images (64×64) only
- **`'both'`**: Dict with `{'state': ..., 'pixels': ...}`

## Implementation Details

### Environment Wrapper

```python
OGBenchWrapper(
    env,
    obs_type='state' | 'pixels' | 'both',
    language_labeler=CubeTemplateLabeler() | LLaVALabeler(),
)
```

- Adds `info['language_goal']` with language description
- Handles observation type conversion transparently
- Gracefully skips labeling on failures

### Template Labeler

Parses state vectors using known indices (determined via `probe_obs_space.py`):

```python
labeler = CubeTemplateLabeler()
language_goal = labeler.label(obs=state, goal=goal_state)
# Returns: "Move the blue cube to the target position"
```

### VLM Labeler

Uses LLaVA-1.5-7B (7B params, ~4GB VRAM in 4-bit quantization):

```python
labeler = LLaVALabeler(device='cuda', load_in_4bit=True)
language_goal = labeler.label(obs=current_image, goal=goal_image)
# Returns: "The robot arm needs to reach up and place the block in the target zone"
```

## Hardware Requirements

- **CPU only**: Works, but slow for VLM
- **GPU (2GB+)**: Recommended for VLM inference
  - LLaVA-1.5-7B with 4-bit quantization: ~4GB VRAM
  - 2080Ti (11GB) or newer: Comfortable

