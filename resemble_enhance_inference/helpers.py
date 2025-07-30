from torch import Tensor


def normalize_tensor(x: Tensor):
    return x / (x.abs().max(dim=-1, keepdim=True).values + 1e-7)


def maybe(fn):
    def _fn(*args):
        if args[0] is None:
            return None
        return fn(*args)

    return _fn
