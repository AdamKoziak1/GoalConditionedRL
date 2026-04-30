"""
VLM-based language labeling using LLaVA-1.5-7B.

Generates rich natural language descriptions of manipulation goals by
comparing current and goal images.
"""
import numpy as np
from PIL import Image
from typing import Optional

from goalconditionedrl.language.base import LanguageLabeler


class LLaVALabeler(LanguageLabeler):
    """
    Language labeler using LLaVA-1.5-7B vision-language model.

    Requires: transformers, bitsandbytes, accelerate, torch, pillow
    """

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        device: str = "cuda",
        load_in_4bit: bool = True,
    ):
        """
        Initialize LLaVA labeler.

        Args:
            model_id: HuggingFace model ID
            device: Device to load model on ('cuda' or 'cpu')
            load_in_4bit: Use 4-bit quantization (~4GB VRAM)
        """
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except ImportError:
            raise ImportError(
                "LLaVA requires transformers. Install with: uv sync --extra vlm"
            )

        self.device = device
        self.model_id = model_id

        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_id)

        # Load model with quantization
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError:
                raise ImportError(
                    "4-bit loading requires bitsandbytes. Install with: uv sync --extra vlm"
                )

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype="float16",
                bnb_4bit_use_double_quant=False,
            )
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id,
            ).to(device)

        self.model.eval()

    def label(self, obs: np.ndarray, goal: np.ndarray) -> str:
        """
        Generate language description comparing current and goal images.

        Args:
            obs: Current image (H x W x 3) as numpy array
            goal: Goal image (H x W x 3) as numpy array

        Returns:
            Language description string
        """
        try:
            # Convert numpy arrays to PIL images
            current_image = Image.fromarray(obs.astype("uint8"))
            goal_image = Image.fromarray(goal.astype("uint8"))

            # Construct prompt
            prompt = (
                "You are a robot manipulation expert. Look at these two robot arm images: "
                "the CURRENT state on the left, and the GOAL state on the right. "
                "Describe in one sentence what action the robot arm needs to perform "
                "to go from the current state to the goal state. Be concise and specific."
            )

            # Create side-by-side image
            combined_image = self._combine_images(current_image, goal_image)

            # Process inputs
            inputs = self.processor(
                text=prompt,
                images=combined_image,
                return_tensors="pt",
            ).to(self.device)

            # Generate
            with __import__("torch").no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    top_p=0.9,
                )

            # Decode output
            output_text = self.processor.decode(
                output_ids[0], skip_special_tokens=True
            )

            # Extract just the response (after prompt)
            if "[/INST]" in output_text:
                response = output_text.split("[/INST]")[-1].strip()
            else:
                response = output_text.replace(prompt, "").strip()

            return response[:200]  # Cap at 200 chars

        except Exception as e:
            return f"Reach the goal state. (Error: {type(e).__name__})"

    @staticmethod
    def _combine_images(current: Image.Image, goal: Image.Image) -> Image.Image:
        """
        Create side-by-side image of current and goal states.

        Args:
            current: Current state image
            goal: Goal state image

        Returns:
            Combined image with current on left, goal on right
        """
        width = current.width + goal.width + 10
        height = max(current.height, goal.height)

        combined = Image.new("RGB", (width, height), color=(255, 255, 255))
        combined.paste(current, (0, 0))
        combined.paste(goal, (current.width + 10, 0))

        return combined
