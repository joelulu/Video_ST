#!/usr/bin/env python3
"""Summarize DiT ranges in a SQLite export from NVIDIA Nsight Systems."""
import argparse
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

STEP = re.compile(r"lingbot_dit_step_(\d+)$")
NS_PER_MS = 1_000_000
CUPTI_HTOD = 1


def duration(intervals):
    total = 0
    end = None
    for lo, hi in sorted(intervals):
        if end is None or lo >= end:
            total += hi - lo
            end = hi
        elif hi > end:
            total += hi - end
            end = hi
    return total


def step_ranges(db):
    sql = """
        SELECT n.start, n.end, n.globalTid, COALESCE(n.text, names.value)
        FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS names ON n.textId = names.id
        WHERE n.end > n.start
          AND COALESCE(n.text, names.value) GLOB 'lingbot_dit_step_*'
        ORDER BY n.start
    """
    ranges = []
    for start, end, tid, name in db.execute(sql):
        match = STEP.fullmatch(name)
        if match:
            ranges.append((int(match.group(1)), start, end, tid))
    return ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, help="nsys export --type sqlite output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"}
        if missing := required - tables:
            parser.error(f"Missing trace tables: {sorted(missing)}")
        api_tables = [f"CUPTI_ACTIVITY_KIND_{kind}" for kind in ("RUNTIME", "DRIVER")
                      if f"CUPTI_ACTIVITY_KIND_{kind}" in tables]
        if not api_tables:
            parser.error("The trace has no CUDA runtime or driver API records")

        ranges = step_ranges(db)
        expected = list(range(1, 9))
        if len(ranges) < len(expected) or [n for n, *_ in ranges[-8:]] != expected:
            parser.error("Expected the last request to contain eight ordered DiT markers")
        selected = ranges[-8:]
        have_memcpy = "CUPTI_ACTIVITY_KIND_MEMCPY" in tables
        kernel_columns = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        full_name_join = (
            "LEFT JOIN StringIds AS full_names ON full_names.id = k.demangledName"
            if "demangledName" in kernel_columns else ""
        )
        full_name_expr = "COALESCE(full_names.value, s.value, '<unknown>')" if full_name_join else "COALESCE(s.value, '<unknown>')"
        rows, names = [], defaultdict(lambda: [0, 0])
        full_names = defaultdict(lambda: [0, 0])
        for step, start, end, tid in selected:
            params = {"start": start, "end": end, "tid": tid}
            launches = " UNION ".join(f"""
                SELECT correlationId FROM {table}
                WHERE start >= :start AND start < :end AND globalTid = :tid
                AND correlationId IS NOT NULL
            """ for table in api_tables)
            # Nsight encodes the process in the upper bits; the low 24 bits of globalTid are the thread ID.
            activity = f"correlationId IN ({launches}) AND (globalPid >> 24) = (:tid >> 24)"
            kernels = db.execute(f"""
                SELECT k.start, k.end, COALESCE(s.value, '<unknown>'), {full_name_expr}
                FROM CUPTI_ACTIVITY_KIND_KERNEL AS k LEFT JOIN StringIds AS s ON s.id = k.shortName
                {full_name_join}
                WHERE {activity}
            """, params).fetchall()
            if not kernels:
                parser.error(f"Step {step} has no correlated kernels; inspect CUDA graph/worker trace coverage")
            copies = db.execute(f"""
                SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE {activity}
            """, params).fetchall() if have_memcpy else []
            gpu = [(a, b) for a, b, _, _ in kernels]
            copy = [(a, b) for a, b, _, _ in copies]
            h2d = [(a, b) for a, b, kind, _ in copies if kind == CUPTI_HTOD]
            gpu_ns, h2d_ns = duration(gpu), duration(h2d)
            overlap = gpu_ns + h2d_ns - duration(gpu + h2d)
            # Some CUDA work completes after the CPU exits the NVTX range.
            wall = max([end, *(b for _, b in gpu + copy)]) - start
            rows.append({
                "step": step,
                "cpu_range_ms": (end - start) / NS_PER_MS,
                "wall_ms": wall / NS_PER_MS,
                "gpu_kernel_busy_ms": gpu_ns / NS_PER_MS,
                "h2d_busy_ms": h2d_ns / NS_PER_MS,
                "h2d_kernel_overlap_ms": overlap / NS_PER_MS,
                "h2d_without_kernel_ms": (h2d_ns - overlap) / NS_PER_MS,
                "all_copy_busy_ms": duration(copy) / NS_PER_MS,
                "unattributed_ms": (wall - duration(gpu + copy)) / NS_PER_MS,
                "h2d_mib": sum(size for _, _, kind, size in copies if kind == CUPTI_HTOD) / (1024 ** 2),
                "kernel_count": len(kernels),
            })
            for a, b, name, full in kernels:
                names[name][0] += b - a
                names[name][1] += 1
                full_names[(name, full)][0] += b - a
                full_names[(name, full)][1] += 1

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "kernels.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel", "sum_ms", "calls"))
        for name, (elapsed, calls) in sorted(names.items(), key=lambda item: -item[1][0]):
            writer.writerow((name, elapsed / NS_PER_MS, calls))

    with (args.output / "kernels_full.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("short_name", "demangled_name", "sum_ms", "calls"))
        for (short, full), (elapsed, calls) in sorted(full_names.items(), key=lambda item: -item[1][0]):
            writer.writerow((short, full, elapsed / NS_PER_MS, calls))

    columns = ("step", "wall_ms", "gpu_kernel_busy_ms", "h2d_busy_ms", "h2d_kernel_overlap_ms",
               "h2d_without_kernel_ms", "unattributed_ms", "h2d_mib")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---:"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(f"{row[key]:.2f}" if key != "step" else str(row[key])
                                         for key in columns) + " |")
    note = ("The table covers the final eight marked forwards. Times are milliseconds, traffic is MiB. "
            "CUDA work is attributed by process and API correlation on the marker thread. "
            "The unattributed column includes time outside observed kernels and copies, so it is not a CPU wait metric. "
            "Timings can overlap across steps; the rows are not additive wall time. "
            "Kernel totals can exceed GPU busy time because kernels can overlap.\n")
    if not have_memcpy:
        note += "This capture has no CUDA memcpy table; 0 in copy columns is unverified.\n"
    table = "\n".join(lines) + "\n\n" + note
    (args.output / "summary.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
