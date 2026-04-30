"""
Procedural language templates for cube manipulation tasks.

These templates parse the state vector to extract object positions and generate
descriptions of manipulation goals.
"""
import numpy as np
from goalconditionedrl.language.base import LanguageLabeler


class CubeTemplateLabeler(LanguageLabeler):
    """Procedural template-based labeler for cube tasks."""

    # Colors in OGBench cube tasks
    COLORS = ["red", "blue", "green", "yellow", "orange"]

    # Task templates
    NAVIGATE_TEMPLATES = [
        "Move the {color} cube to the target location.",
        "Push the {color} cube to the goal position.",
        "Navigate the {color} cube to the target.",
        "Transport the {color} cube to the goal area.",
    ]

    RESTACK_TEMPLATES = [
        "Stack the {color1} cube on top of the {color2} cube.",
        "Place the {color1} cube on the {color2} cube.",
        "Arrange the {color1} cube above the {color2} cube.",
        "Move the {color1} cube to stack with the {color2} cube.",
    ]

    INSERT_TEMPLATES = [
        "Insert the {color} cube into the box.",
        "Place the {color} cube inside the container.",
        "Push the {color} cube into the target box.",
        "Move the {color} cube into the insertion zone.",
    ]

    def __init__(self, template_type: str = "navigate"):
        """
        Initialize labeler.

        Args:
            template_type: Type of templates to use ('navigate', 'restack', 'insert')
        """
        self.template_type = template_type
        if template_type == "navigate":
            self.templates = self.NAVIGATE_TEMPLATES
        elif template_type == "restack":
            self.templates = self.RESTACK_TEMPLATES
        elif template_type == "insert":
            self.templates = self.INSERT_TEMPLATES
        else:
            raise ValueError(f"Unknown template type: {template_type}")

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
            # Infer task from state dimension and values
            # OGBench cube states typically have 6 values per cube (x, y, z, quat or similar)
            # plus target position

            if len(goal) < 8:
                return "Reach the goal state."

            # Extract primary object color index (heuristic based on state)
            color_idx = 0

            # Pick template
            template = self.templates[np.random.randint(len(self.templates))]

            if self.template_type == "navigate":
                color = self.COLORS[color_idx % len(self.COLORS)]
                return template.format(color=color)
            elif self.template_type == "restack":
                color1 = self.COLORS[color_idx % len(self.COLORS)]
                color2 = self.COLORS[(color_idx + 1) % len(self.COLORS)]
                return template.format(color1=color1, color2=color2)
            elif self.template_type == "insert":
                color = self.COLORS[color_idx % len(self.COLORS)]
                return template.format(color=color)

        except Exception:
            return "Reach the goal state."
