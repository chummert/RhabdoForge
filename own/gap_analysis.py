"""
Gap-aligned analysis of RhabdoForge cartridge outputs.

Workflow:
    frames = frames_to_arrays(all_data, meta)          # unflatten per-frame outputs
    resp   = reduce_output(frames['output'])           # (n_frames, N) scalar per cartridge
    segs   = segment_gaps(frames, gap_xPos, gaps_endPos, gap_width_inOrder)
    oms    = pick_ommatidia_by_direction(layout, azimuth_deg=[0, 30, 60, 90], candidates=id_right)
    plot_gap_responses(segs, resp, oms, layout)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm, colors

# meta['visual_output_channels'] == ['R', 'G', 'B', 'gain']
_CHANNEL_IDX = {"R": 0, "G": 1, "B": 2, "gain": 3}
_LUM_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


# --------------------------------------------------------------------------
# 1. unpack the recorded frames
# --------------------------------------------------------------------------
def frames_to_arrays(all_data: list[dict], meta: dict) -> dict:
    """Turn the list-of-dicts take into stacked arrays.

    Returns a dict with:
        t       (n_frames,)             simulation time
        pos     (n_frames, 3)           agent position (x, y, z)
        output  (n_frames, N, R, 4)     per-cartridge, per-rhabdomere RGB+gain
    """
    if not all_data:
        raise ValueError("all_data is empty - nothing was recorded")

    N, R, C = meta["visual_output_shape"]

    t = np.array([row["t"] for row in all_data], dtype=np.float64)
    pos = np.array(
        [[row["pos_x"], row["pos_y"], row["pos_z"]] for row in all_data],
        dtype=np.float32,
    )
    output = np.array(
        [row["output_per_cartridge"] for row in all_data], dtype=np.float32
    ).reshape(len(all_data), N, R, C)

    return {"t": t, "pos": pos, "output": output, "N": N, "R": R}


def load_take(parquet_path, layout_path, meta_path) -> tuple[dict, dict, dict]:
    """Same as frames_to_arrays but reading back a saved take."""
    import json
    import polars as pl

    with open(meta_path) as f:
        meta = json.load(f)
    layout = dict(np.load(layout_path))
    df = pl.read_parquet(parquet_path)
    frames = frames_to_arrays(df.to_dicts(), meta)
    return frames, layout, meta


# --------------------------------------------------------------------------
# 2. collapse (N, R, 4) down to one number per cartridge per frame
# --------------------------------------------------------------------------
def reduce_output(
    output: np.ndarray,
    channel: str = "lum",
    rhabdomere: str | int = "mean",
) -> np.ndarray:
    """(n_frames, N, R, 4) -> (n_frames, N).

    channel     : 'lum' (luminance-weighted RGB), 'mean' (flat RGB mean),
                  or one of 'R', 'G', 'B', 'gain'
    rhabdomere  : 'mean' / 'max' over the R axis, or an int to pick one rhabdomere
    """
    if channel == "lum":
        vals = (output[..., :3] * _LUM_WEIGHTS).sum(axis=-1)
    elif channel == "mean":
        vals = output[..., :3].mean(axis=-1)
    elif channel in _CHANNEL_IDX:
        vals = output[..., _CHANNEL_IDX[channel]]
    else:
        raise ValueError(f"unknown channel {channel!r}")

    if rhabdomere == "mean":
        return vals.mean(axis=-1)
    if rhabdomere == "max":
        return vals.max(axis=-1)
    if isinstance(rhabdomere, (int, np.integer)):
        return vals[..., rhabdomere]
    raise ValueError(f"unknown rhabdomere selector {rhabdomere!r}")


# --------------------------------------------------------------------------
# 3. find the frames where the agent is inside each gap
# --------------------------------------------------------------------------
def segment_gaps(
    frames: dict,
    gap_start,
    gap_end,
    gap_width,
    axis: int = 0,
    pad_s: float = 0.0,
) -> list[dict]:
    """Slice the take into one segment per gap.

    axis  : which component of pos is the flight/gap axis (0 = x)
    pad_s : seconds of context to keep either side of the gap, for baseline

    Each segment dict holds:
        idx        frame indices belonging to this gap (incl. padding)
        t_rel      time relative to gap entry (negative = before entry)
        width      gap width
        in_gap     bool mask over idx, True while strictly inside the gap
        duration   time actually spent inside the gap
    """
    pos_axis = frames["pos"][:, axis]
    t = frames["t"]

    gap_start = np.asarray(gap_start, dtype=float).reshape(len(np.atleast_1d(gap_width)), -1)[:, axis]
    gap_end = np.asarray(gap_end, dtype=float).reshape(len(np.atleast_1d(gap_width)), -1)[:, axis]
    gap_width = np.atleast_1d(np.asarray(gap_width, dtype=float))

    segments = []
    for g, (x0, x1, w) in enumerate(zip(gap_start, gap_end, gap_width)):
        lo, hi = min(x0, x1), max(x0, x1)
        inside = (pos_axis >= lo) & (pos_axis <= hi)
        if not inside.any():
            print(f"[segment_gaps] gap {g} (width {w:.3g}) never entered - skipped")
            continue

        entry_i = int(np.argmax(inside))          # first True
        t_entry = t[entry_i]

        keep = inside.copy()
        if pad_s > 0:
            keep |= (t >= t_entry - pad_s) & (t <= t[inside][-1] + pad_s)

        idx = np.flatnonzero(keep)
        segments.append(
            {
                "gap": g,
                "width": float(w),
                "idx": idx,
                "t_rel": t[idx] - t_entry,
                "in_gap": inside[idx],
                "duration": float(t[inside][-1] - t_entry),
            }
        )

    if not segments:
        raise RuntimeError(
            "No gaps matched any frames. Check that `axis` is the flight axis and "
            "that gap_start/gap_end are in the same coordinate frame as agent.position."
        )
    return segments


# --------------------------------------------------------------------------
# 4. choose which ommatidia to look at
# --------------------------------------------------------------------------
def cartridge_directions(layout: dict) -> tuple[np.ndarray, np.ndarray]:
    """Mean viewing direction per cartridge, in degrees. Azimuth uses a circular mean."""
    az = np.asarray(layout["azimuth"], dtype=np.float64)
    el = np.asarray(layout["elevation"], dtype=np.float64)
    az_mean = np.arctan2(np.sin(az).mean(axis=1), np.cos(az).mean(axis=1))
    return np.degrees(az_mean), np.degrees(el.mean(axis=1))


def pick_ommatidia_by_direction(
    layout: dict,
    azimuth_deg,
    elevation_deg: float = 0.0,
    candidates=None,
) -> np.ndarray:
    """Pick the cartridge closest to each requested (azimuth, elevation) direction.

    candidates : optional array of cartridge indices to restrict the search to
                 (e.g. model.right_ommatidia, so you only sample one eye)
    """
    az, el = cartridge_directions(layout)
    azimuth_deg = np.atleast_1d(np.asarray(azimuth_deg, dtype=float))
    elevation_deg = np.broadcast_to(
        np.atleast_1d(np.asarray(elevation_deg, dtype=float)), azimuth_deg.shape
    )

    if candidates is None:
        pool = np.arange(az.size)
    else:
        pool = np.asarray(candidates)
        if pool.dtype == bool:
            pool = np.flatnonzero(pool)
        pool = pool.astype(int).ravel()

    chosen = []
    for a, e in zip(azimuth_deg, elevation_deg):
        d_az = (az[pool] - a + 180.0) % 360.0 - 180.0   # wrap to [-180, 180)
        d_el = el[pool] - e
        chosen.append(int(pool[np.argmin(d_az**2 + d_el**2)]))
    return np.array(chosen)


# --------------------------------------------------------------------------
# 5. plot
# --------------------------------------------------------------------------
def plot_gap_responses(
    segments: list[dict],
    response: np.ndarray,
    ommatidia,
    layout: dict | None = None,
    align: str = "time",
    share_y: bool = True,
    cmap: str = "viridis",
    figsize_per_row: float = 2.2,
):
    """One row per ommatidium, one line per gap, coloured by gap width.

    response : (n_frames, N) from reduce_output
    align    : 'time'     -> x is seconds since gap entry
               'fraction' -> x is fraction of the gap traversed (0..1),
                             which makes gaps of different width directly comparable
    """
    ommatidia = np.atleast_1d(np.asarray(ommatidia, dtype=int))
    widths = np.array([s["width"] for s in segments])
    norm = colors.Normalize(vmin=widths.min(), vmax=widths.max())
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)

    az = el = None
    if layout is not None:
        az, el = cartridge_directions(layout)

    fig, axes = plt.subplots(
        len(ommatidia),
        1,
        figsize=(8, figsize_per_row * len(ommatidia)),
        sharex=True,
        sharey=share_y,
        squeeze=False,
    )
    axes = axes[:, 0]

    for ax, om in zip(axes, ommatidia):
        for seg in segments:
            y = response[seg["idx"], om]
            if align == "time":
                x = seg["t_rel"]
            elif align == "fraction":
                x = seg["t_rel"] / seg["duration"] if seg["duration"] > 0 else seg["t_rel"]
            else:
                raise ValueError(f"unknown align {align!r}")
            ax.plot(x, y, color=mappable.to_rgba(seg["width"]), lw=1.2)

        ax.axvline(0.0, color="k", ls=":", lw=0.8)   # gap entry
        if align == "fraction":
            ax.axvline(1.0, color="k", ls=":", lw=0.8)

        title = f"cartridge {om}"
        if az is not None:
            title += f"  (az {az[om]:+.0f}\u00b0, el {el[om]:+.0f}\u00b0)"
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("response (a.u.)")

    axes[-1].set_xlabel(
        "time since gap entry (s)" if align == "time" else "fraction of gap traversed"
    )
    cbar = fig.colorbar(mappable, ax=axes.tolist(), pad=0.02)
    cbar.set_label("gap width")
    return fig, axes


def plot_width_tuning(
    segments: list[dict],
    response: np.ndarray,
    ommatidia,
    stat: str = "ptp",
):
    """Collapse each gap traversal to a single number and plot it against gap width.

    stat : 'ptp' (peak-to-peak, i.e. contrast across the traversal),
           'min', 'max', or 'mean'
    """
    ommatidia = np.atleast_1d(np.asarray(ommatidia, dtype=int))
    fn = {"ptp": np.ptp, "min": np.min, "max": np.max, "mean": np.mean}[stat]

    widths = np.array([s["width"] for s in segments])
    order = np.argsort(widths)

    fig, ax = plt.subplots(figsize=(6, 4))
    for om in ommatidia:
        vals = np.array(
            [fn(response[s["idx"][s["in_gap"]], om]) for s in segments]
        )
        ax.plot(widths[order], vals[order], marker="o", label=f"cartridge {om}")

    ax.set_xlabel("gap width")
    ax.set_ylabel(f"{stat} of response in gap (a.u.)")
    ax.legend(fontsize=8)
    return fig, ax
