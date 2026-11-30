"""Small TBI/BGZF readers for audited HTTP-range access without genome downloads.

Only the classic TBI coordinate index is supported. Unknown index formats,
truncated BGZF blocks and incompatible sequence names fail explicitly.
"""
from __future__ import annotations

import gzip
import struct
from typing import Any


def read_tbi(data: bytes) -> dict[str, Any]:
    """Decode a complete standard TBI, retaining per-sequence chunk boundaries."""
    decoded = gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data
    if decoded[:4] != b"TBI\x01":
        raise ValueError("Unsupported index; classic TBI required")
    cursor = 4

    def unpack(fmt: str) -> tuple[Any, ...]:
        nonlocal cursor
        size = struct.calcsize(fmt)
        if cursor + size > len(decoded):
            raise ValueError("Truncated TBI index")
        values = struct.unpack_from(fmt, decoded, cursor)
        cursor += size
        return values

    nref, format_code, seq_col, begin_col, end_col, meta, skip, name_size = unpack("<8i")
    if nref < 1 or name_size < 1 or cursor + name_size > len(decoded):
        raise ValueError("Invalid TBI header")
    names = decoded[cursor:cursor + name_size].rstrip(b"\0").decode("utf-8").split("\0")
    cursor += name_size
    if len(names) != nref:
        raise ValueError("TBI sequence count mismatch")
    sequences = {}
    for name in names:
        bins = {}
        nbin, = unpack("<i")
        if nbin < 0:
            raise ValueError("Invalid bin count")
        for _ in range(nbin):
            bin_id, chunks = unpack("<Ii")
            if chunks < 0:
                raise ValueError("Invalid chunk count")
            bins[bin_id] = [unpack("<QQ") for _ in range(chunks)]
        nlinear, = unpack("<i")
        if nlinear < 0:
            raise ValueError("Invalid linear interval count")
        linear = [unpack("<Q")[0] for _ in range(nlinear)]
        sequences[name] = {"bins": bins, "linear": linear}
    return dict(format_code=format_code, seq_col=seq_col, begin_col=begin_col,
        end_col=end_col, meta=meta, skip=skip, sequences=sequences)


def region_chunks(index: dict[str, Any], chromosome: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return merged virtual chunks for a 1-based closed genomic interval."""
    if not 1 <= start <= end <= 2**29:
        raise ValueError("Invalid TBI interval")
    sequences = index["sequences"]
    choices = [name for name in sequences if name.removeprefix("chr") == chromosome.removeprefix("chr")]
    if len(choices) != 1:
        raise ValueError("Missing/ambiguous sequence in index")
    data = sequences[choices[0]]
    beg, last = start - 1, end - 1
    bins = {0}
    for offset, shift in ((1, 26), (9, 23), (73, 20), (585, 17), (4681, 14)):
        bins.update(range(offset + (beg >> shift), offset + (last >> shift) + 1))
    linear = data["linear"]
    low = linear[beg >> 14] if (beg >> 14) < len(linear) else 0
    chunks = sorted((max(a, low), b) for bin_id in bins for a, b in data["bins"].get(bin_id, []) if b > low)
    merged: list[tuple[int, int]] = []
    for a, b in chunks:
        if a > b:
            raise ValueError("Invalid virtual chunk")
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def bgzf_blocks(data: bytes, *, compressed_start: int = 0) -> list[tuple[int, bytes]]:
    """Verify complete BGZF members; tolerate only an incomplete trailing member."""
    blocks = []
    cursor = 0
    while cursor + 18 <= len(data):
        if data[cursor:cursor + 3] != b"\x1f\x8b\x08" or not data[cursor + 3] & 4:
            raise ValueError("Expected BGZF member boundary")
        xlen, = struct.unpack_from("<H", data, cursor + 10)
        extra_end = cursor + 12 + xlen
        if extra_end > len(data):
            break
        block_size = None
        pos = cursor + 12
        while pos + 4 <= extra_end:
            tag, length = struct.unpack_from("<2sH", data, pos)
            pos += 4
            if pos + length > extra_end:
                raise ValueError("Malformed BGZF extra field")
            if tag == b"BC" and length == 2:
                block_size = struct.unpack_from("<H", data, pos)[0] + 1
            pos += length
        if block_size is None:
            raise ValueError("Gzip response lacks BGZF BC field")
        if cursor + block_size > len(data):
            break
        blocks.append((compressed_start + cursor, gzip.decompress(data[cursor:cursor + block_size])))
        cursor += block_size
    return blocks


def virtual_chunk_text(data: bytes, begin: int, end: int) -> str:
    """Slice validated BGZF blocks using exact TBI virtual offsets."""
    start_block, start_byte = begin >> 16, begin & 0xFFFF
    end_block, end_byte = end >> 16, end & 0xFFFF
    blocks = bgzf_blocks(data, compressed_start=start_block)
    if not blocks or blocks[0][0] != start_block:
        raise ValueError("Chunk starts outside returned BGZF blocks")
    pieces, reached_end = [], False
    for offset, block in blocks:
        if offset > end_block or (offset == end_block and end_byte == 0):
            reached_end = True; break
        left = start_byte if offset == start_block else 0
        right = end_byte if offset == end_block else len(block)
        if left > len(block) or right > len(block) or right < left:
            raise ValueError("Virtual offset outside uncompressed block")
        pieces.append(block[left:right])
        if offset == end_block:
            reached_end = True; break
    if not reached_end:
        relative_end = end_block - start_block
        if end_byte or relative_end > len(data):
            raise ValueError("Truncated virtual chunk")
        # Validate a boundary at the end of the supplied bytes as complete gzip.
        gzip.decompress(data[:relative_end])
    return b"".join(pieces).decode("utf-8")
