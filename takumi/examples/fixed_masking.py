import os

os.environ["TAKUMI_MASKING_BACKEND"] = "jax"

import numpy as np
from takumi.masking import Bernoulli, Corruptor, FixedRate, MaskOnly, backend

corruptor = Corruptor(
    rate=FixedRate(0.15),
    select=Bernoulli(),
    corrupt=MaskOnly(mask_token_id=3),
    special_token_ids=[0, 1, 2, 3],
)

x = backend.to_tensor(np.random.default_rng(0).integers(4, 100, size=(1, 200)))
num_iters = 1000
avg = 0.0
for _ in range(num_iters):
    output = corruptor(x)
    avg += float(backend.cast(output.masked, "float32").mean())

print("Average:", avg / num_iters)
