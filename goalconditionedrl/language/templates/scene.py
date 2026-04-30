"""
Procedural language templates for scene manipulation tasks.

These templates generate descriptions for object interaction goals like
opening drawers, pressing buttons, etc.
"""
import numpy as np
from goalconditionedrl.language.base import LanguageLabeler


class SceneTemplateLabeler(LanguageLabeler):
    """Procedural template-based labeler for scene manipulation tasks."""

    # Task templates by interaction type
    OPEN_TEMPLATES = [
        "Open the drawer.",
        "Pull the drawer open.",
        "Slide the drawer out.",
        "Open the drawer fully.",
    ]

    CLOSE_TEMPLATES = [
        "Close the drawer.",
        "Push the drawer closed.",
        "Slide the drawer in.",
        "Close the drawer completely.",
    ]

    PRESS_TEMPLATES = [
        "Press the button.",
        "Push the button.",
        "Press the red button.",
        "Activate the button by pressing.",
    ]

    GRASP_TEMPLATES = [
        "Grasp the object.",
        "Pick up the object.",
        "Grab the object with the gripper.",
        "Lift and grasp the target object.",
    ]

    PUSH_TEMPLATES = [
        "Push the object to the goal.",
        "Slide the object to the target position.",
        "Push the object across the surface.",
        "Move the object by pushing.",
    ]

    def __init__(self, task_type: str = "open"):
        """
        Initialize labeler.

        Args:
            task_type: Type of task ('open', 'close', 'press', 'grasp', 'push')
        """
        self.task_type = task_type
        if task_type == "open":
            self.templates = self.OPEN_TEMPLATES
        elif task_type == "close":
            self.templates = self.CLOSE_TEMPLATES
        elif task_type == "press":
            self.templates = self.PRESS_TEMPLATES
        elif task_type == "grasp":
            self.templates = self.GRASP_TEMPLATES
        elif task_type == "push":
            self.templates = self.PUSH_TEMPLATES
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def label(self, obs: np.ndarray, goal: np.ndarray) -> str:
        """
        Generate language label for goal state.

        Args:
            obs: Current observation (unused in template mode)
            goal: Goal state observation

        Returns:
            Language description string
        """
        try:
            # Pick random template for variation
            template = self.templates[np.random.randint(len(self.templates))]
            return template

        except Exception:
            return f"Achieve the goal state ({self.task_type} task)."
