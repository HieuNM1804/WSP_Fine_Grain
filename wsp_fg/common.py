"""Paths and model loading shared by the GPU side of WSP-FG (forward tool, evaluation, preparation).

The repository root holds the CLIP code (clip/) and the fine-grained data/metric code (src/); wsp_fg/ holds the
harness. Edited tensors are float32 .npy files named after the state-dict key; they are checked with
edit_rules.check_edit and cast to each parameter's dtype in the model built by clip.model.build_model (fp16 for
most matrices, as in the original release).
"""
import os
import sys

WSP = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(WSP)
HARNESS = os.path.join(WSP, "harness")
SANDBOX_LIB = os.path.join(HARNESS, "sandbox_lib")
MODEL_DIR = os.path.join(WSP, "model")
ORIGINAL_TENSORS = os.path.join(MODEL_DIR, "tensors")
EVAL_DIR = os.path.join(WSP, "eval")
TASKS_DIR = os.path.join(WSP, "tasks")
DEFAULT_WEIGHTS = os.path.join(REPO, "ViT-B-32.pt")

for path in (REPO, SANDBOX_LIB):
    if path not in sys.path:
        sys.path.insert(0, path)


class EditError(Exception):
    pass


def edit_files(directory):
    """{tensor name: path} of the .npy edits in a folder (empty if the folder is missing)."""
    if not directory or not os.path.isdir(directory):
        return {}
    return {f[:-4]: os.path.join(directory, f) for f in sorted(os.listdir(directory)) if f.endswith(".npy")}


def load_state_dict(weights):
    import torch

    try:
        jit = torch.jit.load(weights, map_location="cpu").eval()
        state = dict(jit.state_dict())
        del jit
    except RuntimeError:
        state = torch.load(weights, map_location="cpu")
    return state


def build(weights, edits=None, original_dir=ORIGINAL_TENSORS):
    """CLIP built like the evaluation (fp16 weights), with {name: .npy path} edits applied. Frozen."""
    import numpy as np
    import torch

    from clip.model import build_model
    from edit_rules import check_edit

    model = build_model(load_state_dict(weights))
    applied = []
    if edits:
        params = dict(model.state_dict(keep_vars=True))
        for name, path in sorted(edits.items()):
            if name not in params:
                raise EditError(f"{os.path.basename(path)}: unknown tensor name {name!r}")
            array = np.load(path)
            original = np.load(os.path.join(original_dir, name + ".npy")).astype(np.float32)
            reason = check_edit(name, array, original)
            if reason:
                raise EditError(f"{os.path.basename(path)} refused: {reason}")
            with torch.no_grad():
                params[name].data.copy_(torch.from_numpy(array.astype(np.float32)).to(params[name].dtype))
            applied.append(name)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval(), applied
