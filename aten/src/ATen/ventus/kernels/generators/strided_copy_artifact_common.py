from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

OBJECT_BASE = 0x80000000
BUFFER_SRC_BASE = 0x90000000
BUFFER_DST_BASE = 0x90001000
ARG_BUFFER_BASE = 0x90002000
PDS_BASE = 0x90003000
KERNEL_ID = 0
KERNEL_SIZE = (1, 1, 1)
LDS_SIZE = 0x1000
PDS_SIZE_PER_THREAD = 0x1000
SGPR_USAGE = 64
VGPR_USAGE = 64
OBJECT_ALLOCSIZE = 0x10000000
METADATA_BUFFER_SIZE = 0x40
SRC_BUFFER_SIZE = 0x400
DST_BUFFER_SIZE = 0x400
ARG_BUFFER_SIZE = 0x78
DEFAULT_ENTRY = 0x800000A8


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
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


def derive_entry(object_path: Path, explicit_entry: int | None, symbol_name: str) -> int:
    if explicit_entry is not None:
        return explicit_entry

    candidate_tools: list[Path] = []
    for env_name in ("VENTUS_LLVM_NM_BIN", "VENTUS_NM_BIN"):
        value_str = os.environ.get(env_name)
        if value_str:
            candidate_tools.append(Path(value_str))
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
            if len(parts) < 3 or parts[-1] != symbol_name:
                continue
            try:
                symbol_addr = int(parts[0], 16)
            except ValueError:
                continue
            return OBJECT_BASE + symbol_addr if symbol_addr < OBJECT_BASE else symbol_addr

    return DEFAULT_ENTRY


def build_metadata_values(
    num_warp: int,
    num_thread: int,
    object_size: int,
    entry: int,
) -> tuple[list[int], list[int]]:
    local_threads = num_warp * num_thread
    pds_allocsize = local_threads * PDS_SIZE_PER_THREAD
    metadata_base = PDS_BASE + pds_allocsize

    buffer_bases = [
        BUFFER_SRC_BASE,
        BUFFER_DST_BASE,
        ARG_BUFFER_BASE,
        OBJECT_BASE,
        PDS_BASE,
        metadata_base,
    ]
    buffer_sizes = [
        SRC_BUFFER_SIZE,
        DST_BUFFER_SIZE,
        ARG_BUFFER_SIZE,
        object_size,
        0,
        METADATA_BUFFER_SIZE,
    ]
    buffer_allocsizes = [
        SRC_BUFFER_SIZE,
        DST_BUFFER_SIZE,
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
    return [int.from_bytes(payload[i : i + 4], "little") for i in range(0, len(payload), 4)]


def write_data(path: Path, object_bytes: bytes, metadata_payload_words: list[int]) -> None:
    lines: list[str] = []

    def append(words: list[int]) -> None:
        for word in words:
            lines.append(f"{word & 0xFFFFFFFF:08x}")

    append([0] * (SRC_BUFFER_SIZE // 4))
    append([0] * (DST_BUFFER_SIZE // 4))
    append([
        BUFFER_SRC_BASE,
        BUFFER_DST_BASE,
        1,
        1,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    ])
    append(words_from_bytes(object_bytes))
    append(metadata_payload_words)
    path.write_text("\n".join(lines) + "\n")


def run(symbol_name: str, artifact_stem: str, description: str) -> int:
    args = parse_args(description)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.object.exists():
        raise SystemExit(f"object file not found: {args.object}")

    object_output = args.output_dir / "object.riscv"
    if args.object.resolve() != object_output.resolve():
        shutil.copyfile(args.object, object_output)

    if args.source is not None and args.source.exists():
        shutil.copyfile(args.source, args.output_dir / "object.cl")

    object_bytes = object_output.read_bytes()
    entry = derive_entry(object_output, args.entry, symbol_name)
    metadata_values, metadata_payload_words = build_metadata_values(
        args.num_warp,
        args.num_thread,
        len(object_bytes),
        entry,
    )
    write_metadata(args.output_dir / f"{artifact_stem}.metadata", metadata_values)
    write_data(args.output_dir / f"{artifact_stem}.data", object_bytes, metadata_payload_words)
    return 0
