"""S4 scalar Dr.GRPO-style aggregation with fixed B * max_len normalization.

This isolates only normalization; it does not reproduce an entire training
algorithm or establish an empirical improvement.
"""

import math


def fixed_length_loss(per_token, mask, max_len):
    if (type(max_len) is not int or max_len < 1 or not isinstance(per_token, list)
            or not isinstance(mask, list) or len(per_token) != len(mask)):
        raise ValueError("Invalid batch or maximum length")
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list)
                or len(losses) != len(flags) or len(losses) > max_len
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in losses)
                or any(type(m) is not int or m not in (0, 1) for m in flags)):
            raise ValueError("Invalid token loss or mask")
        total += sum(loss for loss, flag in zip(losses, flags) if flag)
    return total / (len(per_token) * max_len) if per_token else 0.0
