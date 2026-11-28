"""Small V2.3 forward / recurrent backward check without a dataset."""
import argparse

import torch
from torch.nn import functional as F

from jakal_net import JakalNet, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = resolve_device(args.device)
    torch.manual_seed(23)
    model = JakalNet(vocab_size=32, dim=16, heads=4, ff_dim=32,
                     memory_slots=(8, 4, 2)).to(device)
    ids = torch.randint(32, (2, 8), device=device)
    first = model(ids, return_memory_state=True)
    second = model(ids, memory_state=first.recurrent_state, return_memory_state=True)
    loss = F.cross_entropy(second.logits.reshape(-1, 32), ids.reshape(-1))
    loss.backward()
    gradient = model.write_projection.weight.grad
    if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise RuntimeError('Memory writer did not receive a finite, nonzero gradient.')
    print(f'V2.3 smoke passed | device={device} | logits={tuple(second.logits.shape)} | loss={loss.item():.6f}')


if __name__ == '__main__':
    main()
