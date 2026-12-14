"""Hugging Face transformers engine: one image + one prompt -> one generated answer.

torch and transformers are imported inside HFEngine, so this module (and its settings helper)
imports on the Thor host without torch. Swapping the engine (e.g. vLLM) means another module
with the same generate() contract; the runner and the record format stay the same.
"""
from __future__ import annotations

import time

# Settings keys taken from the model cards. presence_penalty is not a transformers generate()
# argument: it is applied by PresencePenaltyLogitsProcessor (same meaning as in vLLM/SGLang).
_GENERATE_KEYS = {"do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "max_new_tokens"}
_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def hf_generate_kwargs(gen: dict) -> tuple[dict, float]:
    """Split a models.json settings dict into (generate() kwargs, presence_penalty).

    min_p == 0 means "off" and is dropped. Unknown keys are an error, so a typo in
    models.json can't silently fall back to a default.
    """
    unknown = set(gen) - _GENERATE_KEYS - {"presence_penalty"}
    if unknown:
        raise ValueError(f"unknown generation settings: {sorted(unknown)}")
    kwargs = {k: v for k, v in gen.items() if k in _GENERATE_KEYS}
    if kwargs.get("min_p") == 0:
        del kwargs["min_p"]
    return kwargs, float(gen.get("presence_penalty", 0.0))


def build_messages(user: str, n_images: int = 1, image_labels: list[str] | None = None,
                   system: str | None = None) -> list[dict]:
    """Chat messages: optional system text, then the images (each after its label, if given), then the prompt.
    One image without labels is the pilot's layout."""
    content = []
    for k in range(n_images):
        if image_labels:
            content.append({"type": "text", "text": image_labels[k]})
        content.append({"type": "image"})
    content.append({"type": "text", "text": user})
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    return messages + [{"role": "user", "content": content}]


class PresencePenaltyLogitsProcessor:
    """Subtract `penalty` once from the logit of every token already generated (not prompt tokens).

    transformers (5.23) merges user processors before temperature/top-k/top-p/min-p, so the
    penalty is applied to the raw logits, as vLLM and SGLang do.
    """

    def __init__(self, penalty: float, prompt_len: int):
        self.penalty = float(penalty)
        self.prompt_len = int(prompt_len)

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_len:]
        if generated.shape[1] == 0 or self.penalty == 0.0:
            return scores
        seen = scores.new_zeros(scores.shape)
        seen.scatter_(1, generated, 1.0)
        return scores - self.penalty * seen


class HFEngine:
    """Loads official weights with transformers (bf16, sdpa attention) on the GPU."""

    def __init__(self, model_id: str, dtype: str = "bfloat16", attn_implementation: str = "sdpa",
                 device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=getattr(torch, dtype), attn_implementation=attn_implementation, device_map=device)
        self.model.eval()
        tok = self.processor.tokenizer
        # End of turn is <|im_end|>; some configs only list <|endoftext|> as eos, so set both.
        self.stop_ids = [tok.convert_tokens_to_ids(t) for t in _STOP_TOKENS]
        self.pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
        self.patch_size = int(self.processor.image_processor.patch_size)

    def render(self, system: str | None, user: str, think: bool, n_images: int = 1,
               image_labels: list[str] | None = None) -> str:
        """The chat-template text (image placeholders, before the processor expands them)."""
        return self.processor.apply_chat_template(build_messages(user, n_images, image_labels, system),
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=think)

    def generate(self, image, system: str | None, user: str, think: bool, gen: dict, seed: int,
                 image_labels: list[str] | None = None) -> dict:
        """image: one PIL image, or a list (e.g. [previous keyframe, current]); boxes and points refer to
        the last one, and model_image_wh is the last image's size as the model saw it."""
        torch = self._torch
        t0 = time.perf_counter()
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        text = self.render(system, user, think, n_images=len(images), image_labels=image_labels)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        _, grid_h, grid_w = (int(v) for v in inputs["image_grid_thw"][-1])
        model_image_wh = [grid_w * self.patch_size, grid_h * self.patch_size]
        n_in = int(inputs["input_ids"].shape[1])

        from transformers import LogitsProcessorList

        kwargs, presence = hf_generate_kwargs(gen)
        processors = LogitsProcessorList([PresencePenaltyLogitsProcessor(presence, n_in)] if presence else [])
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs, eos_token_id=self.stop_ids, pad_token_id=self.pad_id,
                                      logits_processor=processors)
        torch.cuda.synchronize()
        new = out[0, n_in:]
        n_out = int(new.shape[0])
        last = int(new[-1]) if n_out else None
        raw_text = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        return {
            "raw_text": raw_text,
            "n_input_tokens": n_in,
            "n_output_tokens": n_out,
            "finish_reason": "stop" if last in self.stop_ids else "length",
            "latency_s": round(time.perf_counter() - t0, 3),
            "model_image_wh": model_image_wh,
        }
