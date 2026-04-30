from abc import ABC, abstractmethod
import numpy as np


class LanguageLabeler(ABC):
    """Abstract base class for language labelers."""

    @abstractmethod
    def label(self, obs: np.ndarray, goal: np.ndarray) -> str:
        """
        Generate a language description for reaching the goal state from current obs.

        Args:
            obs: Current observation (state or pixels)
            goal: Goal observation (state or pixels)

        Returns:
            Language description string
        """
        pass
