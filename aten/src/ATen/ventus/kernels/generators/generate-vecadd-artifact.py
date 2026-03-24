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
BUFFER_B_BASE = 0x90001000
BUFFER_C_BASE = 0x90002000
ARG_BUFFER_BASE = 0x90003000
PDS_BASE = 0x90004000
KERNEL_ID = 0
KERNEL_SIZE = (1, 1, 1)
LDS_SIZE = 0x1000
PDS_SIZE_PER_THREAD = 0x1000
SGPR_USAGE = 64
VGPR_USAGE = 64
OBJECT_ALLOCSIZE = 0x10000000
METADATA_BUFFER_SIZE = 0x40
ARG_BUFFER_SIZE = 0x0C
DEFAULT_ENTRY = 0x800000A8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vecadd metadata/data artifacts.")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--num-warp", type=int, required=True)
    parser.add_argument("--num-thread", type=int, required=True)
    parser.add_argument("--object", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seed-object", type=Path)
    parser.add_argument("--entry", type=lambda value: int(value, 0), default=None)
    return parser.parse_args()


def format_u64_lines(value: int) -> list[str]:
    value &= (1 << 64) - 1
    low = value & 0xFFFFFFFF
    high = (value >> 32) & 0xFFFFFFFF
    return [f"{low:08x}", f"{high:08x}"]


def write_metadata(path: Path, values: list[int]) -> None:
    lines: list[str] = []
    for value in values:
        lines.extend(format_u64_lines(value))
    path.write_text("\n".join(lines) + "\n")


def read_object_bytes(object_path: Path) -> bytes:
    return object_path.read_bytes()


def derive_entry(object_path: Path, explicit_entry: int | None) -> int:
    if explicit_entry is not None:
        return explicit_entry

    candidate_tools = []
    for env_name in ("VENTUS_LLVM_NM_BIN", "VENTUS_NM_BIN"):
        value = Path(value_str) if (value_str := os.environ.get(env_name)) else None
        if value is not None:
            candidate_tools.append(value)
    for tool_name in ("llvm-nm", "nm"):
        resolved = shutil.which(tool_name)
        if resolved:
            candidate_tools.append(Path(resolved))

    for tool in candidate_tools:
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
            symbol = parts[-1]
            if symbol not in {"vecadd", "vectorAdd"}:
                continue
            try:
                symbol_addr = int(parts[0], 16)
            except ValueError:
                continue
            if symbol_addr < OBJECT_BASE:
                return OBJECT_BASE + symbol_addr
            return symbol_addr

    return DEFAULT_ENTRY


def build_metadata_values(num_warp: int, num_thread: int, object_size: int, entry: int) -> tuple[list[int], list[int]]:
    local_threads = num_warp * num_thread
    buffer_bytes = local_threads * 4
    pds_allocsize = local_threads * PDS_SIZE_PER_THREAD
    metadata_base = PDS_BASE + pds_allocsize

    buffer_bases = [
        BUFFER_A_BASE,
        BUFFER_B_BASE,
        BUFFER_C_BASE,
        ARG_BUFFER_BASE,
        OBJECT_BASE,
        PDS_BASE,
        metadata_base,
    ]
    buffer_sizes = [
        buffer_bytes,
        buffer_bytes,
        buffer_bytes,
        ARG_BUFFER_SIZE,
        object_size,
        0,
        METADATA_BUFFER_SIZE,
    ]
    buffer_allocsizes = [
        buffer_bytes,
        buffer_bytes,
        buffer_bytes,
        ARG_BUFFER_SIZE,
        OBJECT_ALLOCSIZE,
        pds_allocsize,
        METADATA_BUFFER_SIZE,
    ]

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

    metadata_payload_words = [
        entry,
        ARG_BUFFER_BASE,
        1,
        local_threads,
        1,
        1,
        local_threads,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    return metadata_values, metadata_payload_words


def words_from_bytes(payload: bytes) -> list[int]:
    pad = (-len(payload)) % 4
    if pad:
        payload += b"\x00" * pad
    return [int.from_bytes(payload[index : index + 4], "little") for index in range(0, len(payload), 4)]


def write_data(
    path: Path,
    num_warp: int,
    num_thread: int,
    object_bytes: bytes,
    metadata_payload_words: list[int],
) -> None:
    local_threads = num_warp * num_thread
    buffer_bytes = local_threads * 4
    lines: list[str] = []

    def float_to_word(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", value))[0]

    def append_word_lines(words: list[int]) -> None:
        for word in words:
            lines.append(f"{word & 0xFFFFFFFF:08x}")

    buffer_a = [float_to_word(float(index)) for index in range(local_threads)]
    buffer_b = [float_to_word(float(local_threads - index)) for index in range(local_threads)]
    buffer_c = [0] * (buffer_bytes // 4)
    append_word_lines(buffer_a)
    append_word_lines(buffer_b)
    append_word_lines(buffer_c)
    append_word_lines([BUFFER_A_BASE, BUFFER_B_BASE, BUFFER_C_BASE])
    append_word_lines(words_from_bytes(object_bytes))
    append_word_lines(metadata_payload_words)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    object_source = args.object
    if not object_source.exists() and args.seed_object is not None and args.seed_object.exists():
        object_source = args.seed_object

    if not object_source.exists():
        raise SystemExit(f"object file not found: {args.object}")

    object_output = args.output_dir / "object.riscv"
    if object_source.resolve() != object_output.resolve():
        shutil.copyfile(object_source, object_output)

    if args.source is not None and args.source.exists():
        shutil.copyfile(args.source, args.output_dir / "object.cl")

    object_bytes = read_object_bytes(object_output)
    entry = derive_entry(object_output, args.entry)
    metadata_values, metadata_payload_words = build_metadata_values(
        args.num_warp,
        args.num_thread,
        len(object_bytes),
        entry,
    )

    write_metadata(args.output_dir / "vecadd_0.metadata", metadata_values)
    write_data(
        args.output_dir / "vecadd_0.data",
        args.num_warp,
        args.num_thread,
        object_bytes,
        metadata_payload_words,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
