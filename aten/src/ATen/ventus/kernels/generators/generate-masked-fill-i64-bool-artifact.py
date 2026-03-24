#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
from pathlib import Path

OBJECT_BASE = 0x80000000
BUFFER_A_BASE = 0x90000000
BUFFER_MASK_BASE = 0x90001000
BUFFER_SCALAR_BASE = 0x90002000
BUFFER_OUT_BASE = 0x90003000
ARG_BUFFER_BASE = 0x90004000
PDS_BASE = 0x90005000
KERNEL_ID = 0
KERNEL_SIZE = (1, 1, 1)
LDS_SIZE = 0x1000
PDS_SIZE_PER_THREAD = 0x1000
SGPR_USAGE = 64
VGPR_USAGE = 64
OBJECT_ALLOCSIZE = 0x10000000
METADATA_BUFFER_SIZE = 0x40
ARG_BUFFER_SIZE = 0x14
DEFAULT_ENTRY = 0x800000A8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vecmaskedfilli64bool artifacts.")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--num-warp", type=int, required=True)
    parser.add_argument("--num-thread", type=int, required=True)
    parser.add_argument("--object", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--entry", type=lambda value: int(value, 0), default=None)
    return parser.parse_args()


def format_u64_lines(value: int) -> list[str]:
    value &= (1 << 64) - 1
    return [f"{value & 0xFFFFFFFF:08x}", f"{(value >> 32) & 0xFFFFFFFF:08x}"]


def write_metadata(path: Path, values: list[int]) -> None:
    lines: list[str] = []
    for value in values:
        lines.extend(format_u64_lines(value))
    path.write_text("\n".join(lines) + "\n")


def derive_entry(object_path: Path, explicit_entry: int | None) -> int:
    if explicit_entry is not None:
        return explicit_entry
    candidates = []
    for env_name in ("VENTUS_LLVM_NM_BIN", "VENTUS_NM_BIN"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))
    for tool_name in ("llvm-nm", "nm"):
        resolved = shutil.which(tool_name)
        if resolved:
            candidates.append(Path(resolved))
    for tool in candidates:
        try:
            output = subprocess.check_output(
                [str(tool), "-S", "--defined-only", str(object_path)],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            continue
        for line in output.splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            if parts[-1] not in {"vecmaskedfilli64bool", "vectorMaskedFillI64Bool"}:
                continue
            try:
                addr = int(parts[0], 16)
            except ValueError:
                continue
            return OBJECT_BASE + addr if addr < OBJECT_BASE else addr
    return DEFAULT_ENTRY


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def build_metadata_values(num_warp: int, num_thread: int, object_size: int, entry: int) -> tuple[list[int], list[int]]:
    local_threads = num_warp * num_thread
    input_bytes = local_threads * 8
    mask_bytes = align_up(local_threads, 4)
    scalar_bytes = 8
    output_bytes = local_threads * 8
    pds_allocsize = local_threads * PDS_SIZE_PER_THREAD
    metadata_base = PDS_BASE + pds_allocsize
    buffer_bases = [
        BUFFER_A_BASE,
        BUFFER_MASK_BASE,
        BUFFER_SCALAR_BASE,
        BUFFER_OUT_BASE,
        ARG_BUFFER_BASE,
        OBJECT_BASE,
        PDS_BASE,
        metadata_base,
    ]
    buffer_sizes = [input_bytes, mask_bytes, scalar_bytes, output_bytes, ARG_BUFFER_SIZE, object_size, 0, METADATA_BUFFER_SIZE]
    buffer_allocsizes = [input_bytes, mask_bytes, scalar_bytes, output_bytes, ARG_BUFFER_SIZE, OBJECT_ALLOCSIZE, pds_allocsize, METADATA_BUFFER_SIZE]
    metadata_values = [
        OBJECT_BASE,
        KERNEL_ID,
        *KERNEL_SIZE,
        num_thread,
        num_warp,
        metadata_base,
        LDS_SIZE,
        PDS_SIZE_PER_THREAD,
        SGPR_USAGE,
        VGPR_USAGE,
        PDS_BASE,
        len(buffer_bases),
        *buffer_bases,
        *buffer_sizes,
        *buffer_allocsizes,
    ]
    metadata_payload_words = [entry, ARG_BUFFER_BASE, 1, local_threads, 1, 1, local_threads, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    return metadata_values, metadata_payload_words


def words_from_bytes(payload: bytes) -> list[int]:
    pad = (-len(payload)) % 4
    if pad:
        payload += b"\x00" * pad
    return [int.from_bytes(payload[i : i + 4], "little") for i in range(0, len(payload), 4)]


def i64_words(value: int) -> list[int]:
    low, high = struct.unpack("<II", struct.pack("<q", value))
    return [low, high]


def append(lines: list[str], words: list[int]) -> None:
    for word in words:
        lines.append(f"{word & 0xFFFFFFFF:08x}")


def write_data(path: Path, num_warp: int, num_thread: int, object_bytes: bytes, metadata_payload_words: list[int]) -> None:
    local_threads = num_warp * num_thread
    mask_buffer = align_up(local_threads, 4)
    lines: list[str] = []
    append(lines, [i for index in range(local_threads) for i in i64_words(index)])
    append(lines, [0x01000100] * (mask_buffer // 4))
    append(lines, i64_words(7))
    append(lines, [0] * (local_threads * 2))
    append(lines, [BUFFER_A_BASE, BUFFER_MASK_BASE, BUFFER_SCALAR_BASE, BUFFER_OUT_BASE, local_threads])
    append(lines, words_from_bytes(object_bytes))
    append(lines, metadata_payload_words)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    object_output = args.output_dir / "object.riscv"
    if args.object.resolve() != object_output.resolve():
        shutil.copyfile(args.object, object_output)
    if args.source and args.source.exists():
        shutil.copyfile(args.source, args.output_dir / "object.cl")
    object_bytes = object_output.read_bytes()
    entry = derive_entry(object_output, args.entry)
    metadata_values, metadata_payload_words = build_metadata_values(args.num_warp, args.num_thread, len(object_bytes), entry)
    write_metadata(args.output_dir / "vecmaskedfilli64bool_0.metadata", metadata_values)
    write_data(args.output_dir / "vecmaskedfilli64bool_0.data", args.num_warp, args.num_thread, object_bytes, metadata_payload_words)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
