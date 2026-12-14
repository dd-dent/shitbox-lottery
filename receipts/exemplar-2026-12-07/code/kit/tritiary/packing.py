# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


_TRITS_PER_BYTE = 5
_POWERS_NP = np.array([1, 3, 9, 27, 81], dtype=np.int32)


def pack_trits(tensor: Tensor) -> tuple[Tensor, tuple[int, ...], int]:
    import torch

    if tensor.numel() > 0:
        mn, mx = tensor.min().item(), tensor.max().item()
        if mn < -1 or mx > 1:
            raise ValueError(
                f"pack_trits expects values in {{-1, 0, +1}}, got range [{mn}, {mx}]"
            )

    shape = tuple(tensor.shape)
    if tensor.numel() == 0:
        return torch.empty(0, dtype=torch.uint8), shape, 0

    flat = tensor.reshape(-1).to(torch.int32) + 1

    n = flat.numel()
    pad = (_TRITS_PER_BYTE - n % _TRITS_PER_BYTE) % _TRITS_PER_BYTE
    if pad > 0:
        flat = torch.cat([flat, torch.ones(pad, dtype=torch.int32)])

    groups = flat.reshape(-1, _TRITS_PER_BYTE)
    powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=groups.device)
    packed = (groups * powers).sum(dim=1).to(torch.uint8)

    return packed, shape, pad


def pack_trits_np(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, ...], int]:
    if arr.size > 0:
        mn, mx = int(arr.min()), int(arr.max())
        if mn < -1 or mx > 1:
            raise ValueError(
                f"pack_trits expects values in {{-1, 0, +1}}, got range [{mn}, {mx}]"
            )

    shape = tuple(arr.shape)
    if arr.size == 0:
        return np.empty(0, dtype=np.uint8), shape, 0

    flat = arr.reshape(-1).astype(np.int32) + 1

    n = flat.size
    pad = (_TRITS_PER_BYTE - n % _TRITS_PER_BYTE) % _TRITS_PER_BYTE
    if pad > 0:
        flat = np.concatenate([flat, np.ones(pad, dtype=np.int32)])

    groups = flat.reshape(-1, _TRITS_PER_BYTE)
    packed = (groups * _POWERS_NP).sum(axis=1).astype(np.uint8)

    return packed, shape, pad


def unpack_trits(packed: Tensor, shape: tuple[int, ...], pad: int) -> Tensor:
    import torch

    total = 1
    for s in shape:
        total *= s
    if total == 0:
        return torch.empty(shape, dtype=torch.int8)

    values = packed.to(torch.int32).unsqueeze(1).expand(-1, _TRITS_PER_BYTE)
    divisors = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32, device=packed.device)
    trits = (values // divisors) % 3
    trits = trits.reshape(-1)[:total]
    return (trits - 1).to(torch.int8).reshape(shape)


def unpack_trits_np(packed: np.ndarray, shape: tuple[int, ...], pad: int) -> np.ndarray:
    total = 1
    for s in shape:
        total *= s
    if total == 0:
        return np.empty(shape, dtype=np.int8)

    values = packed.astype(np.int32)[:, None]
    trits = (values // _POWERS_NP) % 3
    trits = trits.reshape(-1)[:total]
    return (trits - 1).astype(np.int8).reshape(shape)


def sparse_delta_np(
    a_packed: np.ndarray,
    b_packed: np.ndarray,
    shape: tuple[int, ...],
    pad: int,
) -> dict[str, np.ndarray]:
    if a_packed.shape != b_packed.shape:
        raise ValueError(
            f"sparse_delta: shape mismatch {a_packed.shape} vs {b_packed.shape}"
        )

    a = unpack_trits_np(a_packed, shape, pad).reshape(-1)
    b = unpack_trits_np(b_packed, shape, pad).reshape(-1)
    diff = np.nonzero(a != b)[0].astype(np.int32)
    new_vals = b[diff].astype(np.int8)
    return {"positions": diff, "values": new_vals}


def apply_delta_np(
    base_packed: np.ndarray,
    delta: dict[str, np.ndarray],
    shape: tuple[int, ...],
    pad: int,
) -> np.ndarray:
    if delta["positions"].size == 0:
        return base_packed.copy()

    flat = unpack_trits_np(base_packed, shape, pad).reshape(-1).copy()
    flat[delta["positions"]] = delta["values"]
    new_packed, _, _ = pack_trits_np(flat.reshape(shape))
    return new_packed


class _BitWriter:
    __slots__ = ("buf", "cur", "nbits")

    def __init__(self) -> None:
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write(self, value: int, count: int) -> None:
        for i in range(count - 1, -1, -1):
            bit = (value >> i) & 1
            self.cur = (self.cur << 1) | bit
            self.nbits += 1
            if self.nbits == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.nbits = 0

    def finish(self) -> bytes:
        if self.nbits > 0:
            self.buf.append(self.cur << (8 - self.nbits))
            self.cur = 0
            self.nbits = 0
        return bytes(self.buf)


class _BitReader:
    __slots__ = ("data", "byte_idx", "bit_idx")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_idx = 0
        self.bit_idx = 0

    def read(self, count: int) -> int:
        out = 0
        for _ in range(count):
            if self.byte_idx >= len(self.data):
                return out
            byte = self.data[self.byte_idx]
            bit = (byte >> (7 - self.bit_idx)) & 1
            out = (out << 1) | bit
            self.bit_idx += 1
            if self.bit_idx == 8:
                self.bit_idx = 0
                self.byte_idx += 1
        return out


def _f32_bits(x: np.float32) -> int:
    return int(np.array([x], dtype=np.float32).view(np.uint32)[0])


def _bits_f32(u: int) -> np.float32:
    return np.array([u & 0xFFFFFFFF], dtype=np.uint32).view(np.float32)[0]


def gorilla_encode(xs: np.ndarray) -> bytes:
    xs = np.ascontiguousarray(xs, dtype=np.float32)
    n = int(xs.size)
    header = n.to_bytes(4, "big", signed=False)

    if n == 0:
        return header

    u32 = xs.view(np.uint32).astype(np.uint64)

    bw = _BitWriter()
    bw.write(int(u32[0]), 32)

    prev_leading: int | None = None
    prev_trailing: int | None = None
    prev_val = int(u32[0])

    for i in range(1, n):
        cur = int(u32[i])
        xor = cur ^ prev_val
        if xor == 0:
            bw.write(0, 1)
        else:
            bw.write(1, 1)
            leading = 32
            trailing = 32
            for b in range(31, -1, -1):
                if (xor >> b) & 1:
                    leading = 31 - b
                    break
            for b in range(32):
                if (xor >> b) & 1:
                    trailing = b
                    break
            meaningful = 32 - leading - trailing

            if (
                prev_leading is not None
                and leading >= prev_leading
                and trailing >= prev_trailing
            ):
                bw.write(0, 1)
                m_len = 32 - prev_leading - prev_trailing
                payload = (xor >> prev_trailing) & ((1 << m_len) - 1)
                bw.write(payload, m_len)
            else:
                bw.write(1, 1)
                bw.write(min(leading, 31), 5)
                length_code = meaningful & 0x3F
                bw.write(length_code, 6)
                payload = (xor >> trailing) & ((1 << meaningful) - 1)
                bw.write(payload, meaningful)
                prev_leading = leading
                prev_trailing = trailing

        prev_val = cur

    return header + bw.finish()


def gorilla_decode(blob: bytes) -> np.ndarray:
    if len(blob) < 4:
        raise ValueError("gorilla blob too short for header")
    n = int.from_bytes(blob[:4], "big", signed=False)
    if n == 0:
        return np.empty(0, dtype=np.float32)

    br = _BitReader(blob[4:])
    first = br.read(32)
    out = np.empty(n, dtype=np.uint32)
    out[0] = first
    prev_val = first
    prev_leading: int | None = None
    prev_trailing: int | None = None

    for i in range(1, n):
        bit = br.read(1)
        if bit == 0:
            out[i] = prev_val
            continue
        ctrl = br.read(1)
        if ctrl == 0:
            if prev_leading is None:
                raise ValueError("gorilla_decode: reuse before any block defined")
            m_len = 32 - prev_leading - prev_trailing
            payload = br.read(m_len)
            xor = payload << prev_trailing
        else:
            leading = br.read(5)
            length_code = br.read(6)
            meaningful = 32 if length_code == 0 else length_code
            trailing = 32 - leading - meaningful
            payload = br.read(meaningful)
            xor = payload << trailing
            prev_leading = leading
            prev_trailing = trailing
        prev_val = (prev_val ^ xor) & 0xFFFFFFFF
        out[i] = prev_val

    return out.view(np.float32)
