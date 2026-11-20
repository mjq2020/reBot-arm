"""Check whether the installed Warp runtime can compile and execute a GPU kernel."""

import json

import numpy as np
import warp as wp


@wp.kernel
def square(values: wp.array(dtype=float), result: wp.array(dtype=float)):
    i = wp.tid()
    result[i] = values[i] * values[i]


wp.init()
values = wp.array(np.arange(16, dtype=np.float32), device="cuda:0")
result = wp.zeros(16, dtype=float, device="cuda:0")
wp.launch(square, dim=16, inputs=[values, result], device="cuda:0")
wp.synchronize()
np.testing.assert_allclose(result.numpy(), np.arange(16, dtype=np.float32) ** 2)
print(json.dumps({"result": "PASS", "warp": wp.__version__, "device": "cuda:0"}), flush=True)
