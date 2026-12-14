"""Tests for vlm.engine_hf.

The settings mapping is pure Python (host pytest). The presence-penalty processor needs torch,
so those tests are skipped on the host and run in the container:
    bash docker/run.sh python -m pytest tests/test_engine_hf.py -q
"""
import pytest

from vlm.engine_hf import hf_generate_kwargs


def test_hf_generate_kwargs_moves_presence_penalty_out_and_drops_zero_min_p():
    card = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 1.5, "repetition_penalty": 1.0, "max_new_tokens": 2048}
    kwargs, presence = hf_generate_kwargs(card)
    assert kwargs == {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                      "repetition_penalty": 1.0, "max_new_tokens": 2048}
    assert presence == 1.5
    assert card["presence_penalty"] == 1.5  # the caller's dict is not changed


def test_hf_generate_kwargs_keeps_nonzero_min_p_and_zero_presence():
    kwargs, presence = hf_generate_kwargs({"temperature": 1.0, "min_p": 0.05, "presence_penalty": 0.0,
                                           "max_new_tokens": 32768})
    assert kwargs == {"temperature": 1.0, "min_p": 0.05, "max_new_tokens": 32768}
    assert presence == 0.0


def test_hf_generate_kwargs_rejects_unknown_keys():
    with pytest.raises(ValueError):
        hf_generate_kwargs({"temperature": 1.0, "num_ctx": 40960})


# --- needs torch (container) ------------------------------------------------------------------

def test_presence_penalty_hits_each_generated_token_once():
    torch = pytest.importorskip("torch")
    from vlm.engine_hf import PresencePenaltyLogitsProcessor
    proc = PresencePenaltyLogitsProcessor(penalty=1.5, prompt_len=2)
    input_ids = torch.tensor([[5, 6, 7, 7, 3]])           # prompt 5, 6; generated 7, 7, 3
    scores = torch.zeros(1, 10)
    out = proc(input_ids, scores)
    want = torch.zeros(1, 10)
    want[0, 7] = -1.5                                      # once, although 7 was generated twice
    want[0, 3] = -1.5
    assert torch.equal(out, want)                          # prompt tokens 5 and 6 untouched


def test_presence_penalty_does_nothing_before_the_first_generated_token():
    torch = pytest.importorskip("torch")
    from vlm.engine_hf import PresencePenaltyLogitsProcessor
    proc = PresencePenaltyLogitsProcessor(penalty=1.5, prompt_len=3)
    scores = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    assert torch.equal(proc(torch.tensor([[1, 2, 3]]), scores), torch.arange(10, dtype=torch.float32).unsqueeze(0))


# --- multi-image messages (exploratory supervisor job) ----------------------------------------------

from vlm.engine_hf import build_messages  # noqa: E402


def test_build_messages_one_image_is_the_pilot_layout():
    assert build_messages("Find the bag.") == [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Find the bag."}]}]


def test_build_messages_two_labelled_images_then_the_prompt():
    msgs = build_messages("Decide.", n_images=2, image_labels=["Previous frame:", "Current frame:"], system="sys")
    assert msgs == [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "text", "text": "Previous frame:"}, {"type": "image"},
                                     {"type": "text", "text": "Current frame:"}, {"type": "image"},
                                     {"type": "text", "text": "Decide."}]}]
