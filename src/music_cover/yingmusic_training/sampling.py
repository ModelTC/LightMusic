"""Resume the shuffled input stream at the next global batch."""

import random


def batches(size, cfg, start, rank, world):
    stride = world * cfg.batch_size
    offset = start * cfg.accumulation * stride + rank * cfg.batch_size
    current = -1
    for _ in range((cfg.steps - start) * cfg.accumulation):
        batch = []
        for index in range(offset, offset + cfg.batch_size):
            epoch, pos = divmod(index, size)
            if epoch != current:
                order = list(range(size))
                random.Random(f'{cfg.seed}:{epoch}').shuffle(order)
                current = epoch
            batch.append((epoch, order[pos]))
        yield batch
        offset += stride
