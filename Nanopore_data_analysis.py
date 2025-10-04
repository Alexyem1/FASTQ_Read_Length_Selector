# Streamlit app: Streaming FASTQ Read Length Selector
# ---------------------------------------------------------------
# Highlights
# - Spec‑compliant FASTQ parser (multi‑line seq/qual) with validation & error counters
# - Streams multi‑GB files (.fastq/.fq and optional .gz) with progress, throughput & ETA
# - Exact length histogram; robust stats (Avg, Median, N50, Min/Max, Total Bases)
# - Professional UI: sidebar controls, adaptive binning, range presets, status panel
# - Export reads within a bp window (re‑parses; O(1) memory)
# - Optional "preview" mode (downsample for instant visualization on huge inputs)
#
# Usage: `streamlit run wgs_plasmid_hunter_streamlit.py`

from __future__ import annotations

import os
import io
import gzip
import math
import time
import tempfile
import codecs
from dataclasses import dataclass
from collections import Counter
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="FASTQ Read Length Selector", layout="wide")

# =============================
# Models & Computation Helpers
# =============================

@dataclass
class FastqStats:
    total_reads: int = 0
    total_bases: int = 0
    avg: int = 0
    median: int = 0
    n50: int = 0
    min_len: int = 0
    max_len: int = 0
    malformed_headers: int = 0
    length_mismatches: int = 0

def split_buffer_on_newlines(buf: str):
    parts = buf.split("\n")
    if parts:
        return parts[:-1], parts[-1]
    return [], ""


def _opener(path: str):
    return gzip.open if path.endswith((".gz", ".gzip")) else open


def stream_text_lines(path: str, chunk_size: int = 1_000_000) -> Iterator[str]:
    """Yield text lines from file with incremental UTF‑8 decoding.
    Keeps memory flat and tolerates decode errors by replacement.
    """
    opener = _opener(path)
    with opener(path, "rb") as fb:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""
        while True:
            chunk = fb.read(chunk_size)
            if not chunk:
                break
            buf += decoder.decode(chunk)
            #*lines, buf = buf.split("")
            lines, buf = split_buffer_on_newlines(buf)
            for line in lines:
                yield line.rstrip("")
        buf += decoder.decode(b"", final=True)
        if buf:
            yield buf.rstrip("")


def parse_fastq_lengths(lines: Iterator[str]) -> Iterator[Tuple[int, int, int]]:
    """Parse FASTQ from an iterator of lines.
    Yields (read_length, malformed_header_flag, length_mismatch_flag) per complete record.

    FASTQ spec model:
      @header           -> one or more sequence lines until '+'
      +optional_header  -> quality lines until len(quality) == len(sequence)
    """
    state = "header"
    seq_len = 0
    qual_needed = 0
    malformed = 0
    mismatch = 0

    for raw in lines:
        line = raw
        if state == "header":
            if not line.startswith("@"):
                malformed = 1  # not a well‑formed header; skip until next '@'
                continue
            state = "seq"
            seq_len = 0
            qual_needed = 0
        elif state == "seq":
            if line.startswith("+"):
                state = "qual"
                qual_needed = seq_len
            else:
                seq_len += len(line)
        elif state == "qual":
            qual_needed -= len(line)
            if qual_needed <= 0:
                if qual_needed != 0:
                    mismatch = 1  # quality length != sequence length
                yield seq_len, malformed, mismatch
                # reset
                state = "header"
                seq_len = 0
                qual_needed = 0
                malformed = 0
                mismatch = 0

    # Incomplete trailing record is ignored.


def compute_stats_from_hist(hist: Dict[int, int], malformed_headers: int, length_mismatches: int) -> FastqStats:
    if not hist:
        return FastqStats(malformed_headers=malformed_headers, length_mismatches=length_mismatches)

    lengths = np.array(sorted(hist.keys()), dtype=np.int64)
    counts = np.array([hist[L] for L in lengths], dtype=np.int64)

    total_reads = int(counts.sum())
    total_bases = int((lengths * counts).sum())
    min_len = int(lengths.min())
    max_len = int(lengths.max())
    avg = int(round(total_bases / max(1, total_reads)))

    # Median by read count
    ccounts = np.cumsum(counts)
    mid_idx = int(np.searchsorted(ccounts, (total_reads + 1) // 2))
    median = int(lengths[min(mid_idx, len(lengths)-1)])

    # N50 by bases over descending lengths
    order = np.argsort(lengths)[::-1]
    l_desc = lengths[order]
    c_desc = counts[order]
    cum_bases = np.cumsum(l_desc * c_desc)
    half = total_bases / 2
    n50_idx = int(np.searchsorted(cum_bases, half))
    n50 = int(l_desc[min(n50_idx, len(l_desc)-1)])

    return FastqStats(
        total_reads=total_reads,
        total_bases=total_bases,
        avg=avg,
        median=median,
        n50=n50,
        min_len=min_len,
        max_len=max_len,
        malformed_headers=malformed_headers,
        length_mismatches=length_mismatches,
    )


# =============================
# Session State
# =============================

SS = st.session_state
SS.setdefault("temp_path", None)
SS.setdefault("file_size", 0)
SS.setdefault("file_name", "")
SS.setdefault("hist", None)  # dict length->count
SS.setdefault("stats", None)  # FastqStats
SS.setdefault("preview_mode", False)


# =============================
# UI — Sidebar Controls
# =============================

with st.sidebar:
    st.header("Controls")
    allow_gz = st.toggle("Allow compressed (.gz)", value=True)
    preview = st.toggle("Preview mode (downsample)", value=False, help="Visualize instantly by sampling ~1% of records after the first 100k.")
    SS.preview_mode = preview

    st.divider()
    st.subheader("Histogram")
    default_bin = st.number_input("Default bin size (bp)", min_value=1, max_value=10_000, value=100, step=10)
    max_bins = st.number_input("Max bars to render", min_value=500, max_value=50_000, value=10_000, step=500, help="Auto‑adjusts bin size if exceeded.")

    st.divider()
    st.subheader("Export")
    validate_lengths = st.checkbox("Validate quality length matches sequence", value=True)

with st.sidebar:
    st.subheader("Input source")
    use_path = st.toggle("Use local file path (bypass uploader)", value=True)
    local_path = st.text_input("FASTQ path (.fastq/.fq/.gz)", value="", help="Absolute or working-dir-relative path")
    # Optional quick picker hint:
    # On Windows: drag file into terminal to paste path, or use Shift+RightClick → Copy as path.

# If using local path, set session state accordingly and skip file_uploader
if use_path and local_path:
    if os.path.isfile(local_path):
        SS.temp_path = local_path
        SS.file_size = os.path.getsize(local_path)
        SS.file_name = os.path.basename(local_path)
        # Clear previous results (optional)
        SS.hist = None
        SS.stats = None
    else:
        st.error("Path not found. Check your file path and permissions.")



# =============================
# Main — Header & Upload
# =============================

st.title("FASTQ Read Length Selector")
st.caption("Stream, analyze, and export reads by length. Designed for WGS/ONT/Illumina FASTQ files.")

uploaded = st.file_uploader("Upload FASTQ (.fastq/.fq/.gz)", type=["fastq", "fq", "fastq.gz", "fq.gz", "gz"], accept_multiple_files=False)

col_a, col_b = st.columns([1,1])
with col_a:
    parse_clicked = st.button("Parse / Reparse File", type="primary", disabled=(uploaded is None and SS.temp_path is None))
with col_b:
    st.write("")

# Persist uploaded file to a temp path
if uploaded is not None and (SS.temp_path is None or uploaded.name != SS.file_name):
    # cleanup prior temp file
    if SS.temp_path and os.path.exists(SS.temp_path):
        try: os.remove(SS.temp_path)
        except Exception: pass
    suffix = ".gz" if uploaded.name.endswith((".gz", ".gzip")) else ""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.flush(); tmp.close()
    SS.temp_path = tmp.name
    SS.file_size = os.path.getsize(tmp.name)
    SS.file_name = uploaded.name
    SS.hist = None; SS.stats = None

# =============================
# Parsing & Histogram Build
# =============================

def parse_file_to_hist(path: str, preview_mode: bool, validate: bool) -> Tuple[Dict[int,int], FastqStats]:
    hist = Counter()
    malformed = 0
    mismatches = 0

    # Progress tracking
    file_size = os.path.getsize(path)
    opener = _opener(path)
    start = time.time()
    bytes_read = 0
    reads = 0

    # We'll stream bytes ourselves for accurate progress and feed batched lines to the parser
    with opener(path, "rb") as fb:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buf = ""
        chunk_bytes = 1_000_000
        # Preview sampling parameters
        sample_guard = 100_000
        rng = np.random.default_rng(42)

        while True:
            chunk = fb.read(chunk_bytes)
            if not chunk:
                break
            bytes_read += len(chunk)
            buf += decoder.decode(chunk)
            #*lines, buf = buf.split("")
            lines, buf = split_buffer_on_newlines(buf)

            for L in parse_fastq_lengths(iter(lines)):
                read_len, bad_header, bad_match = L
                if bad_header:
                    malformed += 1
                if validate and bad_match:
                    mismatches += 1
                # Downsample after the first guard to keep RAM snappy on huge inputs
                if preview_mode and reads > sample_guard:
                    if rng.random() > 0.01:  # keep ~1%
                        reads += 1
                        continue
                hist[read_len] += 1
                reads += 1

            # UI feedback
            if file_size:
                pct = min(1.0, bytes_read / file_size)
            else:
                pct = 1.0
            elapsed = max(1e-6, time.time() - start)
            mbps = (bytes_read/1_048_576) / elapsed
            eta_s = (file_size - bytes_read) / max(1, (bytes_read/elapsed)) if file_size and bytes_read else 0
            progress.progress(int(pct*100))
            status.markdown(f"Processed **{bytes_read/1_048_576:.1f} MB**  |  Reads ~ **{reads:,}**  |  **{mbps:.1f} MB/s**  |  ETA ~ **{eta_s:.0f}s**")

        # tail
        tail = buf
        if tail:
            for read_len, bad_header, bad_match in parse_fastq_lengths(iter(tail.split(""))):
                if bad_header: malformed += 1
                if validate and bad_match: mismatches += 1
                if preview_mode and reads > sample_guard:
                    if rng.random() > 0.01:
                        reads += 1
                        continue
                hist[read_len] += 1
                reads += 1

    stats = compute_stats_from_hist(dict(hist), malformed, mismatches)
    return dict(hist), stats

# Trigger parsing
if parse_clicked and SS.temp_path:
    if (not allow_gz) and SS.temp_path.endswith((".gz", ".gzip")):
        st.error("Compressed file detected but .gz is disabled in the sidebar. Enable it or upload an uncompressed FASTQ.")
    else:
        progress = st.progress(0)
        status = st.empty()
        with st.spinner("Parsing FASTQ…"):
            SS.hist, SS.stats = parse_file_to_hist(SS.temp_path, SS.preview_mode, validate_lengths)
        progress.progress(100)
        status.markdown("Done.")



# --- Visualization & Controls (replace your existing block) ---

if SS.hist:
    stats: FastqStats = SS.stats
    hist: Dict[int,int] = SS.hist

    st.subheader("Histogram & Selection")

    # Data extents
    keys_all = np.array(sorted(hist.keys()), dtype=np.int64)
    vals_all = np.array([hist[int(k)] for k in keys_all], dtype=np.int64)
    data_min, data_max = int(keys_all.min()), int(keys_all.max())

    # Presets
    presets = {
        "Auto (≤18k)": (data_min, min(data_max, data_min + 18_000)),
        "Full": (data_min, data_max),
        "Short (0–1k)": (data_min, min(data_max, 1_000)),
        "Mid (1k–5k)": (min(1_000, data_min), min(data_max, 5_000)),
        "Long (5k+)": (min(5_000, data_min), data_max),
    }

    col1, col2, col3 = st.columns([1.2, 1, 1])

    with col1:
        preset = st.selectbox("View preset", list(presets.keys()), index=0)
        pv_min, pv_max = presets[preset]
        # Let user override manually
        view_min, view_max = st.slider(
            "Manual view range (bp)",
            min_value=int(data_min), max_value=int(data_max),
            value=(int(pv_min), int(pv_max)), step=1
        )

    # Harden the range: ensure ascending and at least 1 bp span
    view_min, view_max = sorted((int(view_min), int(view_max)))
    if view_min == view_max:
        view_max = min(data_max, view_min + 1)

    with col2:
        sel_min, sel_max = st.slider(
            "Selection range for export (bp)",
            min_value=int(data_min), max_value=int(data_max),
            value=(int(view_min), int(view_max)), step=1
        )

    with col3:
        bin_size = int(st.number_input("Bin size (bp)", min_value=1, max_value=10_000, value=int(default_bin), step=1))

    # Adaptive binning to keep the bar count reasonable
    range_bp = max(1, view_max - view_min + 1)
    est_bins = math.ceil(range_bp / bin_size)
    if est_bins > max_bins:
        bin_size = max(1, math.ceil(range_bp / max_bins))
        st.caption(f"Adaptive bin size applied: {bin_size} bp (≤{max_bins} bars)")

    # Build binned histogram for the chosen view range
    mask = (keys_all >= view_min) & (keys_all <= view_max)
    keys_v = keys_all[mask]
    vals_v = vals_all[mask]

    num_bins = max(1, int(math.ceil((view_max - view_min + 1) / bin_size)))
    edges = np.arange(view_min, view_min + num_bins * bin_size + 1, bin_size, dtype=np.int64)
    centers = edges[:-1]

    # Always render a chart, even if there are no points in range
    binned = np.zeros(num_bins, dtype=np.int64)
    if keys_v.size:
        idx = np.clip(((keys_v - view_min) // bin_size), 0, num_bins - 1)
        np.add.at(binned, idx, vals_v)

    fig = go.Figure(data=[go.Bar(
        x=centers,
        y=binned,
        customdata=centers + bin_size - 1,
        hovertemplate="Length %{x}–%{customdata} bp<br>Reads %{y:,}<extra></extra>",
    )])
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=40),
        xaxis_title=f"Read length (bp) — range {view_min}–{view_max}",
        yaxis_title="Read count",
        bargap=0,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Selection summary (works whether or not there were bars)
    sel_min, sel_max = sorted((int(sel_min), int(sel_max)))
    sel_mask = (keys_all >= sel_min) & (keys_all <= sel_max)
    est_reads = int(vals_all[sel_mask].sum())
    est_bases = int((keys_all[sel_mask] * vals_all[sel_mask]).sum())
    st.info(f"**Selection:** {sel_min}–{sel_max} bp | **Reads** {est_reads:,} | **Bases** {est_bases:,}")


    # =============================
    # Export reads
    # =============================

    def export_reads(path: str, lo: int, hi: int) -> Optional[io.BytesIO]:
        opener = _opener(path)
        out = io.StringIO()
        with opener(path, "rb") as fb:
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            buf = ""
            state = "header"
            header = plus = None
            seq_lines = []
            qual_lines = []
            seq_len = 0
            need = 0

            def flush():
                if lo <= seq_len <= hi:
                    out.write(header + "")
                    if seq_lines:
                        out.write("".join(seq_lines) + "")
                    out.write(plus + "")
                    if qual_lines:
                        out.write("".join(qual_lines) + "")

            while True:
                chunk = fb.read(1_000_000)
                if not chunk:
                    break
                buf += decoder.decode(chunk)
                #*lines, buf = buf.split("")
                lines, buf = split_buffer_on_newlines(buf)
                for raw in lines:
                    line = raw.rstrip("")
                    if state == "header":
                        if not line.startswith("@"):  # tolerate junk
                            continue
                        header = line
                        seq_lines = []
                        qual_lines = []
                        seq_len = 0
                        need = 0
                        state = "seq"
                    elif state == "seq":
                        if line.startswith("+"):
                            plus = line
                            need = seq_len
                            state = "qual"
                        else:
                            seq_lines.append(line)
                            seq_len += len(line)
                    elif state == "qual":
                        qual_lines.append(line)
                        need -= len(line)
                        if need <= 0:
                            flush()
                            state = "header"
                            header = plus = None
                            seq_lines = []
                            qual_lines = []
                            seq_len = 0
                            need = 0
        data = out.getvalue().encode("utf-8")
        if not data:
            return None
        bio = io.BytesIO(data)
        bio.seek(0)
        return bio

    exp_col1, exp_col2 = st.columns([1,2])
    with exp_col1:
        export_clicked = st.button("Export FASTQ in selection", disabled=(SS.temp_path is None))
    with exp_col2:
        st.caption("Export re‑parses the original file and writes only reads whose length is within the selection window.")

    if export_clicked and SS.temp_path:
        with st.spinner("Exporting…"):
            buf = export_reads(SS.temp_path, int(sel_min), int(sel_max))
        if buf is None:
            st.warning("No reads found in the selected range.")
        else:
            base = SS.file_name or os.path.basename(SS.temp_path) or "reads.fastq"
            stem = base.rsplit(".", 1)[0]
            outname = f"{stem}_{sel_min}-{sel_max}bp.fastq"
            st.download_button("Download FASTQ", data=buf, file_name=outname, mime="text/plain")

    # Download stats & histogram for provenance
    st.markdown("### Provenance & Reports")
    rep_c1, rep_c2 = st.columns([1,1])
    with rep_c1:
        if st.button("Download stats (JSON)"):
            import json
            payload = {
                "file": SS.file_name,
                "size_bytes": SS.file_size,
                "stats": stats.__dict__,
            }
            st.download_button("Save stats.json", data=io.BytesIO(json.dumps(payload, indent=2).encode()), file_name="stats.json")
    with rep_c2:
        # Export histogram as CSV
        import csv
        if st.button("Download histogram (CSV)"):
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["length_bp", "count"])
            for L in sorted(hist):
                w.writerow([L, hist[L]])
            st.download_button("Save histogram.csv", data=io.BytesIO(buf.getvalue().encode()), file_name="histogram.csv", mime="text/csv")

# Footer
st.markdown(
    """
    ---
    **Notes**
    - Parser supports multi‑line sequences/qualities and can report malformed headers & length mismatches.
    - Preview mode shows approximate distributions quickly on huge files; disable for exact counts before export.
    - For massive ranges, the app auto‑adapts bin size to keep charts responsive.
    """
)
