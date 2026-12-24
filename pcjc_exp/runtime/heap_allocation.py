"""Exact-order incremental bit allocation using a priority queue."""

from __future__ import annotations

import heapq
from typing import Callable, List, Sequence


def allocate_incremental_bits(
    *,
    initial_bits: Sequence[Sequence[int]],
    bit_choices: Sequence[int],
    row_params: Sequence[int],
    bit_budget: float,
    distortion: Callable[[int, int, int], float],
    full_tie_break: bool,
) -> List[List[int]]:
    choices = [int(value) for value in bit_choices]
    bits = [[int(value) for value in layer] for layer in initial_bits]
    used = sum(
        sum(value * int(row_params[layer]) for value in layer_bits)
        for layer, layer_bits in enumerate(bits)
    )
    heap = []

    def push(layer: int, channel: int) -> None:
        current = bits[layer][channel]
        index = choices.index(current)
        if index + 1 >= len(choices):
            return
        next_bits = choices[index + 1]
        extra = (next_bits - current) * int(row_params[layer])
        gain = distortion(layer, channel, current) - distortion(layer, channel, next_bits)
        if gain <= 0:
            return
        ratio = gain / max(1, extra)
        if full_tie_break:
            key = (-ratio, -gain, layer, channel, -next_bits)
        else:
            key = (-ratio, layer, channel)
        heapq.heappush(heap, (key, layer, channel, current, next_bits, extra))

    for layer, layer_bits in enumerate(bits):
        for channel in range(len(layer_bits)):
            push(layer, channel)

    while heap:
        _, layer, channel, expected_current, next_bits, extra = heapq.heappop(heap)
        if bits[layer][channel] != expected_current:
            continue
        if used + extra > float(bit_budget) + 1e-9:
            continue
        bits[layer][channel] = int(next_bits)
        used += int(extra)
        push(layer, channel)
    return bits
