#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
from pathlib import Path

OBJECT_BASE = 0x80000000
BUFFER_SELF_BASE = 0x90000000
BUFFER_T1_BASE = 0x90001000
BUFFER_T2_BASE = 0x90002000
BUFFER_VALUE_BASE = 0x90003000
BUFFER_OUT_BASE = 0x90004000
ARG_BUFFER_BASE = 0x90005000
PDS_BASE = 0x90006000
KERNEL_ID = 0
KERNEL_SIZE = (1, 1, 1)
LDS_SIZE = 0x1000
PDS_SIZE_PER_THREAD = 0x1000
SGPR_USAGE = 64
VGPR_USAGE = 64
OBJECT_ALLOCSIZE = 0x10000000
METADATA_BUFFER_SIZE = 0x40
ARG_BUFFER_SIZE = 0x18
DEFAULT_ENTRY = 0x800000A8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vecaddcmulf32 artifacts.")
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
            if parts[-1] not in {"vecaddcmul_f32", "vecaddcmulf32"}:
                continue
            try:
                addr = int(parts[0], 16)
            except ValueError:
                continue
            return OBJECT_BASE + addr if addr < OBJECT_BASE else addr
    return DEFAULT_ENTRY


def words_from_bytes(payload: bytes) -> list[int]:
    pad = (-len(payload)) % 4
    if pad:
        payload += b"\x00" * pad
    return [int.from_bytes(payload[i : i + 4], "little") for i in range(0, len(payload), 4)]


def write_data(path: Path, num_warp: int, num_thread: int, object_bytes: bytes, metadata_payload_words: list[int]) -> None:
    local_threads = num_warp * num_thread
    lines: list[str] = []

    def float_to_word(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", value))[0]

    def append(words: list[int]) -> None:
        for word in words:
            lines.append(f"{word & 0xFFFFFFFF:08x}")

    buf_self = [float_to_word(float(i)) for i in range(local_threads)]
    buf_t1 = [float_to_word(float(i)) for i in range(local_threads)]
    buf_t2 = [float_to_word(float(i)) for i in range(local_threads)]
    buf_value = [float_to_word(1.0)] * local_threads
    output_words = [0] * local_threads
    append(buf_self)
    append(buf_t1)
    append(buf_t2)
    append(buf_value)
    append(output_words)
    append([BUFFER_SELF_BASE, BUFFER_T1_BASE, BUFFER_T2_BASE, BUFFER_VALUE_BASE, BUFFER_OUT_BASE, local_threads])
    append(words_from_bytes(object_bytes))
    append(metadata_payload_words)
    path.write_text("\n".join(lines) + "\n")


def build_metadata_values(num_warp: int, num_thread: int, object_size: int, entry: int) -> tuple[list[int], list[int]]:
    local_threads = num_warp * num_thread
    buffer_bytes = local_threads * 4
    pds_allocsize = local_threads * PDS_SIZE_PER_THREAD
    metadata_base = PDS_BASE + pds_allocsize
    buffer_bases = [BUFFER_SELF_BASE, BUFFER_T1_BASE, BUFFER_T2_BASE, BUFFER_VALUE_BASE, BUFFER_OUT_BASE, ARG_BUFFER_BASE, OBJECT_BASE, PDS_BASE, metadata_base]
    buffer_sizes = [buffer_bytes, buffer_bytes, buffer_bytes, buffer_bytes, buffer_bytes, ARG_BUFFER_SIZE, object_size, 0, METADATA_BUFFER_SIZE]
    buffer_allocsizes = [buffer_bytes, buffer_bytes, buffer_bytes, buffer_bytes, buffer_bytes, ARG_BUFFER_SIZE, OBJECT_ALLOCSIZE, pds_allocsize, METADATA_BUFFER_SIZE]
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
    write_metadata(args.output_dir / "vecaddcmulf32_0.metadata", metadata_values)
    write_data(args.output_dir / "vecaddcmulf32_0.data", args.num_warp, args.num_thread, object_bytes, metadata_payload_words)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
