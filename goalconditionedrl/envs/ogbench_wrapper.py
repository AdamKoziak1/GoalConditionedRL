import gymnasium as gym
import numpy as np
from typing import Optional, Union, Tuple, Dict, Any

from goalconditionedrl.language.base import LanguageLabeler


class OGBenchWrapper(gym.Wrapper):
    """
    Gymnasium wrapper for OGBench environments with language augmentation.

    Adds language descriptions to info dict and supports different observation modalities.
    """

    def __init__(
        self,
        env: gym.Env,
        obs_type: str = "state",
        language_labeler: Optional[LanguageLabeler] = None,
        render_size: Tuple[int, int] = (64, 64),
    ):
        """
        Args:
            env: OGBench environment to wrap
            obs_type: 'state' | 'pixels' | 'both'
            language_labeler: Optional LanguageLabeler to add language descriptions
            render_size: Size for rendering (height, width)
        """
        super().__init__(env)
        assert obs_type in ("state", "pixels", "both")
        self.obs_type = obs_type
        self.language_labeler = language_labeler
        self.render_size = render_size

        # Store last goal for language labeling
        self._last_goal = None
        self._last_goal_rendered = None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Reset and augment observation with language goal if labeler is provided."""
        obs, info = self.env.reset(seed=seed, options=options)

        # Store goal for language labeling
        self._last_goal = info.get("goal")
        self._last_goal_rendered = info.get("goal_rendered")

        return self._process_obs(obs, info)

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Step and augment info with language goal if labeler is provided."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._augment_info(info)

    def _process_obs(
        self, obs: np.ndarray, info: Dict[str, Any]
    ) -> Tuple[Any, Dict[str, Any]]:
        """Process observation based on obs_type and augment info with language."""
        info = self._augment_info(info)

        if self.obs_type == "state":
            return obs, info
        elif self.obs_type == "pixels":
            pixels = self.env.render()
            if pixels is None:
                pixels = np.zeros((*self.render_size, 3), dtype=np.uint8)
            return pixels, info
        else:  # 'both'
            pixels = self.env.render()
            if pixels is None:
                pixels = np.zeros((*self.render_size, 3), dtype=np.uint8)
            return {"state": obs, "pixels": pixels}, info

    def _augment_info(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """Add language goal to info dict if labeler is available."""
        if self.language_labeler is not None and self._last_goal is not None:
            try:
                if self.obs_type == "state" or self.obs_type == "both":
                    # Use state observations for labeling
                    language_goal = self.language_labeler.label(
                        obs=info.get("observation", np.array([])), goal=self._last_goal
                    )
                else:
                    # Use pixels for labeling
                    current_pixels = self.env.render()
                    if current_pixels is None:
                        current_pixels = np.zeros((*self.render_size, 3), dtype=np.uint8)
                    goal_pixels = self._last_goal_rendered
                    if goal_pixels is None:
                        goal_pixels = np.zeros((*self.render_size, 3), dtype=np.uint8)
                    language_goal = self.language_labeler.label(
                        obs=current_pixels, goal=goal_pixels
                    )
                info["language_goal"] = language_goal
            except Exception as e:
                # If labeling fails, just skip it
                info["language_goal"] = f"[Labeling error: {str(e)}]"

        return info
