"""Frame-time report from Vexport session logs: where the frame time went, interval by interval, offline.

    python -I tools/frametime_report.py %LOCALAPPDATA%\\Vexport\\logs\\play-1130-203618.log
    python -I tools/frametime_report.py LOG --drop-fps 20 --json
    python -I tools/frametime_report.py --compare OLD.log NEW.log

Reads the lines the host writes every ~5 s (the "N fps, M ms/frame (...)" frame line and the copystat lines right
after it) and the ones it writes every ~1 s (preparing, asking about title memory, the card's clock, frames waited,
residency), strips the ANSI colour codes and times every line from the log's first timestamp. The sync cost by the
console's memory class (memclass.rs, one line a frame line) is reported as per-class world medians.

Intervals. A frame line at time T reports the frames since the frame line before it, so the interval of frame line
i is (T[i-1], T[i]]. With --attach interval (the default) a companion line goes to the frame line whose interval it
falls in, widened by --slack seconds (0.5) past T so the copystat block printed just after the frame line belongs
to it; several companions of one kind in an interval are averaged (the residency counters, which are cumulative,
keep the last). --attach preceding gives each companion to the nearest frame line before it instead, within 1.5x
the usual frame-line spacing.

A frame line with --world-draws (1000) or more draws a frame counts as world; fewer is a menu or loading. The
session medians, the drops and the comparison are over world intervals only.

Drops: a world interval under --drop-fps (15) or over 1.5x the world median ms/frame. Each gets the likely causes
ranked by their ratio to the session's world median: copies, list steps, refreshes, guard waits, page faults,
frames waited, the card's busy share and memory (the world median of the PC's free memory over this interval's,
or (1 + this interval's share of residency looks under pressure) over (1 + the median share), whichever says more).
A median under a small floor (0.5 ms, 100 faults, 1 ms waited, 5 % busy) is raised to it so near-zero medians do
not make every interval look like a hundredfold jump.

Standard library only. Prints plain ASCII; --json prints one JSON document instead.
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
LINE_RE = re.compile(r"^\s*(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d(?:\.\d+)?)Z?\s+([A-Z]+)\s+([\w:]+):\s?(.*)$")
NUM = r"(-?\d+(?:\.\d+)?)"

FRAME_RE = re.compile(NUM + r" fps,\s*" + NUM + r" ms/frame")
CONTEXT_RE = re.compile(r"player context:.*?\b(InVehicle|OnFoot)\b")

# kind -> (field, regex); a field missing from a line is left out, never guessed.
FIELDS = {
    "frame": [
        ("preparing_ms", NUM + r" preparing"),
        ("copies_ms", r"copies " + NUM + r" ms"),
        ("copies_mb", r"copies " + NUM + r" ms " + NUM + r" MB"),
        ("textures_ms", r"textures " + NUM + r" ms"),
        ("textures_mb", r"textures " + NUM + r" ms " + NUM + r" MB"),
        ("gpu_ms", NUM + r" on the GPU"),
        ("copyback_ms", NUM + r" copying back"),
        ("copyback_mb", r"copying back " + NUM + r" MB"),
    ],
    "preparing": [
        ("write_watch_ms", NUM + r" ms asking the write watch"),
        ("flight_writes_ms", NUM + r" putting the title's bytes"),
        ("list_steps_ms", NUM + r" in the lists' steps"),
        ("refreshes_ms", r"refreshes " + NUM),
        ("refresh_flushes", r"refreshes " + NUM + r" in " + NUM + r" flushes"),
    ],
    "asking": [
        ("kernel_askings", NUM + r" kernel askings"),
        ("askings_mb", r"kernel askings over " + NUM + r" MB"),
        ("askings_ms", r"kernel askings over " + NUM + r" MB \(" + NUM + r" ms"),
        ("blocks_read_only", NUM + r" blocks made read-only"),
        ("blocks_opened", NUM + r" opened by ourselves"),
        ("guard_wait_ms", NUM + r" ms waiting for the guards"),
        ("protect_ms", NUM + r" ms changing protections"),
    ],
    "copies": [
        ("submissions", NUM + r" submissions"),
        ("page_faults", NUM + r" page faults"),
        ("watches", NUM + r" watches"),
        ("watches_ms", r"watches " + NUM + r" ms"),
        ("checked_mb", NUM + r" MB checked"),
        ("unchanged_mb", NUM + r" MB unchanged"),
        ("guard_faults", NUM + r" guard faults"),
    ],
    "clock": [
        ("card_idle_ms", r"nothing of ours queued " + NUM + r" ms"),
        ("card_busy_pct", r"about " + NUM + r"% busy"),
        ("card_wait_ms", r"waiting for the card " + NUM + r" ms"),
    ],
    "waited": [
        ("waited_avg_ms", NUM + r" ms on average"),
        ("waited_max_ms", r"the longest " + NUM + r" ms"),
        ("presents", r"\(" + NUM + r" presents\)"),
    ],
    "residency": [
        ("looks", NUM + r" looks a second apart"),
        ("under_pressure", NUM + r" under pressure"),
        ("pressure_physical", r"under pressure \(" + NUM + r" of them"),
        ("low_commit", NUM + r" with less than [\d.]+ GiB left to commit"),
        ("least_free_mb", r"least seen: " + NUM + r" MB of physical memory free"),
        ("least_commit_mb", r"MB of physical memory free, " + NUM + r" MB left to commit"),
        ("alloc_failed", r"allocations failed for want of memory " + NUM),
    ],
    "memory": [
        ("private_mb", NUM + r" MB private"),
        ("resident_mb", r"\(" + NUM + r" MB of it in memory"),
        ("pc_free_mb", r"the PC has " + NUM + r" MB free"),
        ("commit_left_mb", r"MB free and " + NUM + r" MB left to commit"),
    ],
    "guards_alone": [
        ("guards_alone_ms", r"per frame: " + NUM + r" ms a frame in all"),
        ("remaps_quick", r"remaps without them held alone " + NUM + r" a frame"),
        ("remaps_alone", r"remaps without them held alone [0-9.]+ a frame, with " + NUM),
    ],
    "blocks": [
        ("upload_mb", NUM + r" MB of upload buffers"),
        ("upload_held_mb", r"upload buffers \(" + NUM + r" MB held"),
        ("shared_mb", NUM + r" MB of shared buffers"),
        ("shared_held_mb", r"shared buffers \(" + NUM + r" MB held"),
    ],
}
COMPILED = {kind: [(name, re.compile(rx)) for name, rx in fields] for kind, fields in FIELDS.items()}
CUMULATIVE = {"residency"}          # counters since the start: keep the last in an interval
MAXED = {"waited_max_ms"}           # the longest of the interval, not the mean

DEFAULT_SPACING = 5.0

# The sync cost by the console's memory class (crate vexport-gpu, memclass.rs, cost_line), one line a frame-rate
# window: per class the host copies alive now and, per frame, what keeping them in sync took.
CLASS_COST_PREFIX = "sync cost by the console's class"
CLASSES = [("CPU only", "cpu_only"), ("GPU read-only", "gpu_read_only"), ("write-combined", "write_combined"),
           ("shared", "shared"), ("in no class", "no_class")]
CLASS_KEYS = {name: key for name, key in CLASSES}
# (key, header, width, precision) in the order the line has them.
CLASS_FIELDS = [("copies", "copies", 7, 0), ("alive_mb", "aliveMB", 8, 0), ("refreshed_mb", "upMB", 7, 1),
                ("refresh_ms", "upms", 6, 2), ("guard_faults", "faults", 7, 0), ("read_only_mb", "roMB", 6, 1),
                ("watch_asked_mb", "wwMB", 7, 1), ("landed_mb", "backMB", 7, 1), ("fetched_mb", "fetchMB", 8, 1),
                ("pieces", "pieces", 7, 0)]
CLASS_COST_RE = re.compile(
    r"(CPU only|GPU read-only|write-combined|shared|in no class): (?:none|" + NUM + r" copies " + NUM
    + r" MB, up " + NUM + r" MB " + NUM + r" ms, " + NUM + r" faults, ro " + NUM + r" MB, ww " + NUM
    + r" MB, back " + NUM + r"/" + NUM + r" MB " + NUM + r" pieces)")

# The spike recorder's lines (crate vexport-gpu, host/spikes.rs, VEXPORT_SPIKES).
SLOW_RE = re.compile(r"slow frame: " + NUM + r" ms \(median " + NUM + r" ms\) at " + NUM + r" s: (.*)$")
SLOW_BEFORE_RE = re.compile(r"slow frame, the frame before it: " + NUM + r" ms: (.*)$")
# One part: a name (which may hold a comma, "guard waits, all threads"), its ms, then MB or a count.
PART_RE = re.compile(r"(.+?) " + NUM + r" ms(?: " + NUM + r" MB| \((\d+)\))?(?:, |$)")
# The parts of the line that are wholes of others ("card busy" holds the GPU's parts, the submitting thread's
# work holds most of the rest): listed, but not taken for the cause.
SLOW_WHOLES = {"card busy", "card idle", "submitting thread working", "preparing", "on the GPU"}


def slow_parts(body):
    """The parts and the tail of a slow-frame line's body: ({name: ms}, {"page_faults": .., "draws": ..,
    "free_mb": .., "not_logged": ..})."""
    head, _, tail = body.partition("; page faults ")
    parts = {}
    if head != "nothing counted":
        for m in PART_RE.finditer(head):
            parts[m.group(1).strip()] = float(m.group(2))
    extra = {}
    for key, rx in (("page_faults", r"^(\d+)"), ("draws", r"draws (\d+)"),
                    ("free_mb", r"free physical memory (\d+) MB"), ("not_logged", r"(\d+) slow frames before it")):
        m = re.search(rx, tail)
        if m:
            extra[key] = float(m.group(1))
    return parts, extra


def classify(target, msg):
    """The kind of a timestamped line, from its target and the start of its message, or None."""
    if not target.startswith("vexport_gpu"):
        return None
    if target.endswith("::host"):
        if FRAME_RE.match(msg):
            return "frame"
        if msg.startswith("preparing per frame"):
            return "preparing"
        if msg.startswith("asking about title memory"):
            return "asking"
        if msg.startswith("the card's clock per frame"):
            return "clock"
    elif target.endswith("::copystat"):
        if msg.startswith("copies per frame"):
            return "copies"
        if msg.startswith("memory:"):
            return "memory"
        if msg.startswith("the guards held alone"):
            return "guards_alone"
        if msg.startswith("memory in blocks"):
            return "blocks"
    elif target.endswith("::memclass") and msg.startswith(CLASS_COST_PREFIX):
        return "class_cost"
    elif target.endswith("::behind") and msg.startswith("frames waited"):
        return "waited"
    elif target.endswith("::residency") and "since the start" in msg:
        return "residency"
    return None


def class_cost(msg):
    """The numbers of a sync-cost line as {"cc_<class>_<field>": value}; a class written "none" is all zeros."""
    out = {}
    for m in CLASS_COST_RE.finditer(msg):
        cls = CLASS_KEYS[m.group(1)]
        for (key, _, _, _), value in zip(CLASS_FIELDS, m.groups()[1:]):
            out["cc_%s_%s" % (cls, key)] = float(value) if value is not None else 0.0
    return out


def extract(kind, msg):
    """The numbers of one line as a dict of floats; the last group of each regex is the value."""
    if kind == "class_cost":
        return class_cost(msg)
    if kind == "frame":
        m = FRAME_RE.match(msg)
        out = {"fps": float(m.group(1)), "ms_frame": float(m.group(2))}
        d = re.search(r"(\d+) draws/frame", msg)
        if d:
            out["draws"] = float(d.group(1))
        # The breakdown is the first parenthesis; later parts of the line reuse words like "copies".
        start = msg.find("(", m.end())
        end = msg.find(")", start) if start >= 0 else -1
        body = msg[start:end + 1] if start >= 0 and end > start else ""
    else:
        out = {}
        body = msg
    for name, rx in COMPILED[kind]:
        m = rx.search(body)
        if m:
            out[name] = float(m.groups()[-1])
    return out


def parse_log(path):
    """Read one log: the frame lines, the companion lines and the player-context changes, all timed in seconds
    from the log's first timestamp."""
    frames, companions, contexts, slow = [], [], [], []
    t0 = None
    last_t = 0.0
    lines = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            lines += 1
            line = ANSI_RE.sub("", raw) if "\x1b" in raw else raw
            m = LINE_RE.match(line)
            if m:
                y, mo, d, hh, mi, ss = m.group(1, 2, 3, 4, 5, 6)
                sec = float(ss)
                ts = datetime(int(y), int(mo), int(d), int(hh), int(mi), int(sec), tzinfo=timezone.utc).timestamp()
                ts += sec - int(sec)
                if t0 is None:
                    t0 = ts
                last_t = ts - t0
                target, msg = m.group(8), m.group(9).rstrip()
                kind = classify(target, msg)
                if target.startswith("vexport_gpu") and msg.startswith("slow frame"):
                    sm = SLOW_RE.match(msg)
                    if sm:
                        parts, extra = slow_parts(sm.group(4))
                        slow.append(dict(t=last_t, ms=float(sm.group(1)), median=float(sm.group(2)),
                                         at=float(sm.group(3)), parts=parts, before=None, **extra))
                        continue
                    bm = SLOW_BEFORE_RE.match(msg)
                    if bm and slow and slow[-1]["before"] is None:
                        parts, extra = slow_parts(bm.group(2))
                        slow[-1]["before"] = dict(ms=float(bm.group(1)), parts=parts, **extra)
                    continue
                if kind == "frame":
                    rec = extract(kind, msg)
                    rec["t"] = last_t
                    frames.append(rec)
                elif kind:
                    companions.append((last_t, kind, extract(kind, msg)))
                elif "player context" in msg:
                    c = CONTEXT_RE.search(msg)
                    if c:
                        contexts.append((last_t, c.group(1)))
                continue
            # Lines without a timestamp (the title's own "Vexport: ..." prints) take the time of the line before.
            if "player context" in line:
                c = CONTEXT_RE.search(line)
                if c:
                    contexts.append((last_t, c.group(1)))
    return {"path": path, "lines": lines, "duration": last_t, "frames": frames,
            "companions": companions, "contexts": contexts, "slow": slow}


def median(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def percentile(values, p):
    """Linear interpolation between closest ranks; p in 0..100."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    k = (len(v) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def mean(values):
    v = [x for x in values if x is not None]
    return sum(v) / len(v) if v else None


def build_intervals(parsed, attach="interval", slack=0.5, world_draws=1000):
    """One interval per frame line, with its companions merged in."""
    frames = parsed["frames"]
    times = [f["t"] for f in frames]
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    spacing = median(gaps) or DEFAULT_SPACING
    buckets = [dict() for _ in frames]          # kind -> list of dicts
    j = 0
    for t, kind, vals in parsed["companions"]:
        if not frames:
            break
        if attach == "preceding":
            while j + 1 < len(frames) and times[j + 1] <= t:
                j += 1
            if times[j] > t or t - times[j] > 1.5 * spacing:
                continue
        else:
            while j < len(frames) and times[j] + slack < t:
                j += 1
            if j >= len(frames):
                continue
            if j == 0 and times[0] - t > 1.5 * spacing:
                continue
        buckets[j].setdefault(kind, []).append(vals)

    intervals = []
    ctx_i = 0
    contexts = parsed["contexts"]
    state = None
    prev_pressure = None
    for i, f in enumerate(frames):
        start = times[i - 1] if i else max(0.0, times[0] - spacing)
        rec = dict(f)
        rec["start"] = start
        rec["length"] = f["t"] - start
        rec["world"] = f.get("draws", 0) >= world_draws
        rec["companions"] = {}
        for kind, items in buckets[i].items():
            rec["companions"][kind] = len(items)
            if kind in CUMULATIVE:
                rec.update(items[-1])
                continue
            for name in {n for it in items for n in it}:
                vals = [it[name] for it in items if name in it]
                rec[name] = max(vals) if name in MAXED else sum(vals) / len(vals)
        # Residency pressure growth against the interval before that had a residency line.
        if "under_pressure" in rec:
            if prev_pressure is not None:
                rec["pressure_new"] = rec["under_pressure"] - prev_pressure[0]
                looks = rec.get("looks", 0) - prev_pressure[1]
                rec["pressure_looks"] = looks
                if looks > 0:
                    rec["pressure_share"] = min(1.0, max(0.0, rec["pressure_new"] / looks))
            prev_pressure = (rec["under_pressure"], rec.get("looks", 0))
        # Player context: the state carried in plus every change up to the interval's end.
        seen = {state} if state else set()
        while ctx_i < len(contexts) and contexts[ctx_i][0] <= f["t"] + slack:
            state = contexts[ctx_i][1]
            seen.add(state)
            ctx_i += 1
        rec["context"] = "mixed" if len(seen) > 1 else (state or "")
        intervals.append(rec)
    return intervals, spacing


# Figures with a median in the report and the comparison: (key, label, lower is better)
FIGURES = [
    ("fps", "fps", False), ("ms_frame", "ms/frame", True), ("preparing_ms", "preparing ms", True),
    ("copies_ms", "copies ms", True), ("copies_mb", "copies MB", True),
    ("textures_ms", "textures ms", True), ("textures_mb", "textures MB", True),
    ("gpu_ms", "on the GPU ms", True), ("copyback_ms", "copying back ms", True), ("copyback_mb", "copying back MB", True),
    ("draws", "draws/frame", None),
    ("write_watch_ms", "write watch ms", True), ("flight_writes_ms", "flights' writes ms", True),
    ("list_steps_ms", "list steps ms", True), ("refreshes_ms", "refreshes ms", True),
    ("refresh_flushes", "refresh flushes", True),
    ("kernel_askings", "kernel askings", True), ("askings_mb", "askings MB", True), ("askings_ms", "askings ms", True),
    ("blocks_read_only", "blocks made read-only", True), ("blocks_opened", "blocks opened", True),
    ("guard_wait_ms", "guard waits ms", True), ("protect_ms", "changing protections ms", True),
    ("guards_alone_ms", "guards held alone ms", True),
    ("remaps_quick", "remaps without the guards alone", None), ("remaps_alone", "remaps with the guards alone", True),
    ("submissions", "submissions", None), ("page_faults", "page faults", True), ("watches", "watches", True),
    ("watches_ms", "watches ms", True), ("checked_mb", "checked MB", True), ("unchanged_mb", "unchanged MB", None),
    ("guard_faults", "guard faults", True),
    ("card_idle_ms", "card idle ms", None), ("card_busy_pct", "card busy %", None), ("card_wait_ms", "waiting for card ms", True),
    ("waited_avg_ms", "frames waited avg ms", True), ("waited_max_ms", "frames waited max ms", True),
    ("private_mb", "private MB", True), ("resident_mb", "resident MB", True), ("pc_free_mb", "PC free MB", False),
    ("commit_left_mb", "left to commit MB", False),
    ("upload_mb", "upload buffers MB", None), ("shared_mb", "shared buffers MB", None),
    ("pressure_share", "pressure share of looks", True),
]

# Cause candidates for a drop: (name, key, floor for the median so a near-zero median does not explode the ratio)
CAUSES = [
    ("copies", "copies_ms", 0.5), ("list steps", "list_steps_ms", 0.5), ("refreshes", "refreshes_ms", 0.5),
    ("guard waits", "guard_wait_ms", 0.5), ("page faults", "page_faults", 100.0),
    ("frames waited", "waited_avg_ms", 1.0), ("GPU busy", "card_busy_pct", 5.0),
]


def drop_causes(rec, med):
    out = []
    for name, key, floor in CAUSES:
        if key not in rec or med.get(key) is None:
            continue
        base = max(med[key], floor)
        out.append({"cause": name, "key": key, "value": rec[key], "median": med[key], "ratio": rec[key] / base})
    # Memory: low PC free against the median, or more residency looks under pressure than the median interval.
    ratio, note = None, []
    if "pc_free_mb" in rec and med.get("pc_free_mb"):
        ratio = med["pc_free_mb"] / max(rec["pc_free_mb"], 64.0)
        note.append("PC free %d MB vs median %d" % (rec["pc_free_mb"], med["pc_free_mb"]))
    if rec.get("pressure_share") is not None:
        r = (1.0 + rec["pressure_share"]) / (1.0 + (med.get("pressure_share") or 0.0))
        ratio = max(ratio or 0.0, r)
        note.append("%d of %d looks under pressure, median share %.0f%%"
                    % (rec.get("pressure_new", 0), rec.get("pressure_looks", 0),
                       100.0 * (med.get("pressure_share") or 0.0)))
    if ratio is not None:
        out.append({"cause": "memory", "key": "pc_free_mb", "value": rec.get("pc_free_mb"),
                    "median": med.get("pc_free_mb"), "ratio": ratio, "note": ", ".join(note)})
    out.sort(key=lambda c: -c["ratio"])
    return out


def analyse(path, attach="interval", slack=0.5, world_draws=1000, drop_fps=15.0, worst=5):
    parsed = parse_log(path)
    intervals, spacing = build_intervals(parsed, attach, slack, world_draws)
    world = [r for r in intervals if r["world"]]
    med = {key: median(r.get(key) for r in world) for key, _, _ in FIGURES}
    fps = [r["fps"] for r in world]
    last_res = {}
    for t, kind, vals in parsed["companions"]:
        if kind == "residency":
            last_res = vals
    summary = {
        "path": path,
        "lines": parsed["lines"],
        "duration_s": parsed["duration"],
        "frame_lines": len(intervals),
        "frame_line_spacing_s": spacing,
        "world_lines": len(world),
        "world_time_s": sum(r["length"] for r in world),
        "world_fps_mean": mean(fps),
        "world_fps_median": median(fps),
        "world_fps_p10": percentile(fps, 10),
        "world_fps_p1": percentile(fps, 1),
        "world_ms_frame_median": med.get("ms_frame"),
        "world_time_in_vehicle_s": sum(r["length"] for r in world if r["context"] == "InVehicle"),
        "world_time_on_foot_s": sum(r["length"] for r in world if r["context"] == "OnFoot"),
        "residency_totals": last_res,
        "pressure_grew_intervals": sum(1 for r in intervals if r.get("pressure_new", 0) > 0),
        "pressure_grew_world_intervals": sum(1 for r in world if r.get("pressure_new", 0) > 0),
        "worst": [{"t": r["t"], "fps": r["fps"], "ms_frame": r["ms_frame"], "draws": r.get("draws")}
                  for r in sorted(world, key=lambda r: r["fps"])[:worst]],
    }
    limit = 1.5 * med["ms_frame"] if med.get("ms_frame") else None
    drops = []
    for r in world:
        why = []
        if r["fps"] < drop_fps:
            why.append("fps < %g" % drop_fps)
        if limit is not None and r["ms_frame"] > limit:
            why.append("ms/frame > 1.5x median")
        if why:
            drops.append({"t": r["t"], "fps": r["fps"], "ms_frame": r["ms_frame"], "why": why,
                          "context": r["context"], "causes": drop_causes(r, med)})
    return {"summary": summary, "medians": med, "intervals": intervals, "drops": drops,
            "slow": slow_summary(parsed["slow"], worst), "class_cost": class_cost_medians(world)}


def class_cost_medians(world):
    """Per memory class, the world medians of the sync-cost line's figures: {class: {field: median}}, only the
    classes some world interval has a line for (copies and alive MB as they were at each line, the rest per
    frame)."""
    out = {}
    for _, cls in CLASSES:
        row = {key: median(r.get("cc_%s_%s" % (cls, key)) for r in world) for key, _, _, _ in CLASS_FIELDS}
        if any(v is not None for v in row.values()):
            out[cls] = row
    return out


def slow_summary(slow, worst=5):
    """The slow frames: how many, the worst, and per part the mean ms over them and the mean growth over the
    frame before each (where it was logged), largest growth first; the wholes of other parts last."""
    if not slow:
        return {"count": 0}
    names = sorted({n for f in slow for n in f["parts"]})

    def leader(f):
        own = [k for k in f["parts"] if k not in SLOW_WHOLES]
        return max(own, key=lambda k: f["parts"][k]) if own else None

    leaders = [leader(f) for f in slow]
    parts = []
    for n in names:
        pairs = [(f["parts"].get(n, 0.0), f["before"]["parts"].get(n, 0.0)) for f in slow if f["before"]]
        parts.append({"part": n, "mean_ms": mean(f["parts"].get(n, 0.0) for f in slow),
                      "grew_ms": mean(a - b for a, b in pairs) if pairs else None,
                      "led": leaders.count(n), "whole": n in SLOW_WHOLES})
    parts.sort(key=lambda p: (p["whole"], -(p["grew_ms"] if p["grew_ms"] is not None else p["mean_ms"])))
    return {
        "count": len(slow),
        "not_logged": sum(f.get("not_logged", 0) for f in slow),
        "ms_median": median(f["ms"] for f in slow),
        "ms_max": max(f["ms"] for f in slow),
        "page_faults_mean": mean(f.get("page_faults", 0) for f in slow),
        "free_mb_least": min((f["free_mb"] for f in slow if "free_mb" in f), default=None),
        "worst": [{"t": f["t"], "ms": f["ms"], "median": f["median"],
                   "top": sorted(((k, v) for k, v in f["parts"].items() if k not in SLOW_WHOLES),
                                 key=lambda kv: -kv[1])[:3]}
                  for f in sorted(slow, key=lambda f: -f["ms"])[:worst]],
        "parts": parts,
    }


# ---------------------------------------------------------------------------------------------- text output

def fmt(v, width, prec=1):
    if v is None:
        return "-".rjust(width)
    s = ("%." + str(prec) + "f") % v if prec else "%d" % round(v)
    return s.rjust(width)


def fmt_secs(s):
    s = int(round(s or 0))
    return "%d:%02d" % (s // 60, s % 60)


TABLE = [  # header, key, width, precision
    ("offset", "t", 7, 1), ("fps", "fps", 6, 1), ("ms/f", "ms_frame", 7, 1), ("prep", "preparing_ms", 6, 1),
    ("copyms", "copies_ms", 6, 1), ("copyMB", "copies_mb", 7, 1), ("lists", "list_steps_ms", 6, 1),
    ("refr", "refreshes_ms", 6, 1), ("guardW", "guard_wait_ms", 6, 1), ("pgflt", "page_faults", 7, 0),
    ("busy%", "card_busy_pct", 5, 0), ("waited", "waited_avg_ms", 6, 1), ("PCfree", "pc_free_mb", 7, 0),
    ("press", "pressure_new", 5, 0),
]
CTX_SHORT = {"InVehicle": "vehicle", "OnFoot": "foot", "mixed": "mixed", "": "-"}


def render_text(rep, out, show_intervals=True):
    s, med = rep["summary"], rep["medians"]
    w = out.write
    w("Session %s\n" % os.path.basename(s["path"]))
    w("  duration %s (%.1f s), %d frame lines every ~%.1f s, %d world (>= draws threshold)\n"
      % (fmt_secs(s["duration_s"]), s["duration_s"], s["frame_lines"], s["frame_line_spacing_s"], s["world_lines"]))
    w("  world time %s (%.1f s): in vehicle %.0f s, on foot %.0f s\n"
      % (fmt_secs(s["world_time_s"]), s["world_time_s"], s["world_time_in_vehicle_s"], s["world_time_on_foot_s"]))
    if s["world_lines"]:
        w("  world fps: mean %.1f  median %.1f  p10 %.1f  p1 %.1f   median ms/frame %.1f\n"
          % (s["world_fps_mean"], s["world_fps_median"], s["world_fps_p10"], s["world_fps_p1"],
             s["world_ms_frame_median"]))
    res = s["residency_totals"]
    if res:
        w("  residency since the start: %d looks, %d under pressure (%s by physical memory), %s with little left to "
          "commit; least free %s MB, least left to commit %s MB; allocations failed %s\n"
          % (res.get("looks", 0), res.get("under_pressure", 0), fmt(res.get("pressure_physical"), 0, 0).strip(),
             fmt(res.get("low_commit"), 0, 0).strip(), fmt(res.get("least_free_mb"), 0, 0).strip(),
             fmt(res.get("least_commit_mb"), 0, 0).strip(), fmt(res.get("alloc_failed"), 0, 0).strip()))
        w("  pressure grew in %d intervals (%d of them world)\n"
          % (s["pressure_grew_intervals"], s["pressure_grew_world_intervals"]))
    if s["worst"]:
        w("  worst world lines: %s\n" % ", ".join(
            "%.1f fps at %s (%.1f ms)" % (r["fps"], fmt_secs(r["t"]), r["ms_frame"]) for r in s["worst"]))
    w("\n")

    world = [r for r in rep["intervals"] if r["world"]]
    if show_intervals and world:
        w("World intervals (per-frame figures averaged over each ~%.0f s interval)\n" % s["frame_line_spacing_s"])
        head = "".join(h.rjust(wd + 1) for h, _, wd, _ in TABLE) + "  where"
        w(head + "\n")
        for r in world:
            w("".join(" " + fmt(r.get(k), wd, p) for _, k, wd, p in TABLE)
              + "  " + CTX_SHORT.get(r["context"], r["context"]) + "\n")
        w("".join(" " + (fmt(med.get(k), wd, p) if k != "t" else "median".rjust(wd)) for _, k, wd, p in TABLE)
          + "\n\n")

    cc = rep.get("class_cost") or {}
    if cc:
        w("Sync cost by the console's memory class (memclass.rs), world medians: copies alive and their MB now; "
          "per frame refreshed MB and ms, guard faults, MB made read-only, MB write-watch asked, MB landed of MB "
          "fetched in pieces\n")
        w("%-15s" % "class" + "".join(h.rjust(wd + 1) for _, h, wd, _ in CLASS_FIELDS) + "\n")
        for name, cls in CLASSES:
            if cls in cc:
                w("%-15s" % name + "".join(" " + fmt(cc[cls][k], wd, p) for k, _, wd, p in CLASS_FIELDS) + "\n")
        w("\n")

    drops = rep["drops"]
    w("Drops: %d world intervals under the fps floor or over 1.5x the median ms/frame\n" % len(drops))
    for d in drops:
        w("  %s  %5.1f fps %6.1f ms/frame  [%s] %s\n"
          % (fmt_secs(d["t"]).rjust(6), d["fps"], d["ms_frame"], "; ".join(d["why"]),
             CTX_SHORT.get(d["context"], d["context"])))
        for c in d["causes"][:4]:
            if c["cause"] == "memory":
                detail = c.get("note", "")
            else:
                prec = 0 if c["key"] in ("page_faults", "card_busy_pct") else 1
                detail = "%s vs median %s" % (fmt(c["value"], 0, prec).strip(), fmt(c["median"], 0, prec).strip())
            w("      %-14s x%5.2f  %s\n" % (c["cause"], c["ratio"], detail))
    w("\n")

    sl = rep.get("slow") or {"count": 0}
    if sl["count"]:
        w("Slow frames (VEXPORT_SPIKES): %d logged, %d more not logged; median %.1f ms, longest %.1f ms; "
          "page faults %.0f a slow frame; least free physical memory %s MB\n"
          % (sl["count"], sl["not_logged"], sl["ms_median"], sl["ms_max"], sl["page_faults_mean"],
             fmt(sl["free_mb_least"], 0, 0).strip()))
        for f in sl["worst"]:
            w("  %s  %6.1f ms (median %.1f): %s\n" % (fmt_secs(f["t"]).rjust(6), f["ms"], f["median"],
                                                     ", ".join("%s %.1f ms" % kv for kv in f["top"])))
        w("  parts, by how much they grew over the frame before (mean ms a slow frame; slow frames it led)\n")
        for p in sl["parts"][:14]:
            w("    %-36s %7.1f ms  grew %s  led %d%s\n"
              % (p["part"][:36], p["mean_ms"], fmt(p["grew_ms"], 6, 1), p["led"],
                 "  (a whole of others)" if p["whole"] else ""))
        w("\n")


def compare(old, new):
    rows = []
    for key, label, lower_better in FIGURES:
        a, b = old["medians"].get(key), new["medians"].get(key)
        rows.append(_cmp_row(key, label, a, b))
    so, sn = old["summary"], new["summary"]
    head = []
    for key, label in [("world_fps_mean", "world fps mean"), ("world_fps_median", "world fps median"),
                       ("world_fps_p10", "world fps p10"), ("world_fps_p1", "world fps p1"),
                       ("world_time_s", "world time s"), ("duration_s", "duration s"),
                       ("pressure_grew_world_intervals", "pressure grew (world)")]:
        head.append(_cmp_row(key, label, so.get(key), sn.get(key)))
    return {"old": so["path"], "new": sn["path"], "summary": head, "medians": rows,
            "drops": [len(old["drops"]), len(new["drops"])]}


def _cmp_row(key, label, a, b):
    diff = b - a if a is not None and b is not None else None
    pct = 100.0 * diff / abs(a) if diff is not None and a else None
    return {"key": key, "label": label, "old": a, "new": b, "diff": diff, "pct": pct}


def render_compare(cmp, out):
    w = out.write
    w("Comparison  OLD %s  ->  NEW %s\n" % (os.path.basename(cmp["old"]), os.path.basename(cmp["new"])))
    w("%-26s %10s %10s %10s %8s\n" % ("figure (world medians)", "old", "new", "diff", "change"))
    for section in (cmp["summary"], cmp["medians"]):
        for r in section:
            pct = ("%+7.1f%%" % r["pct"]) if r["pct"] is not None else "-".rjust(8)
            diff = ("%+10.1f" % r["diff"]) if r["diff"] is not None else "-".rjust(10)
            w("%-26s %s %s %s %s\n" % (r["label"], fmt(r["old"], 10), fmt(r["new"], 10), diff, pct))
        w("\n")
    w("drops: %d -> %d\n" % tuple(cmp["drops"]))


def _jsonable(rep):
    """Intervals without the per-kind companion counts' noise kept; floats rounded."""
    def clean(v):
        if isinstance(v, float):
            return None if math.isnan(v) or math.isinf(v) else round(v, 3)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    return clean(rep)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Frame-time report from Vexport session logs (offline).")
    ap.add_argument("logs", nargs="*", help="one session log (two are compared, old then new)")
    ap.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"), help="compare the world medians of two logs")
    ap.add_argument("--drop-fps", type=float, default=15.0, help="a world interval under this fps is a drop (15)")
    ap.add_argument("--world-draws", type=float, default=1000, help="draws/frame from which a line is world (1000)")
    ap.add_argument("--attach", choices=("interval", "preceding"), default="interval",
                    help="companion lines go to the frame line whose interval holds them (default) or to the "
                         "nearest frame line before them")
    ap.add_argument("--slack", type=float, default=0.5,
                    help="seconds after a frame line still counted in its interval (0.5)")
    ap.add_argument("--worst", type=int, default=5, help="how many worst world lines to list (5)")
    ap.add_argument("--no-table", action="store_true", help="leave out the per-interval table")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    if args.compare:
        paths = list(args.compare)
    else:
        paths = args.logs
    if not paths or len(paths) > 2:
        ap.error("give one log, or two (or --compare OLD NEW) to compare")
    for p in paths:
        if not os.path.isfile(p):
            ap.error("no such log: %s" % p)
    opts = dict(attach=args.attach, slack=args.slack, world_draws=args.world_draws, drop_fps=args.drop_fps,
                worst=args.worst)
    reps = [analyse(p, **opts) for p in paths]
    out = sys.stdout
    if len(reps) == 1:
        if args.json:
            json.dump(_jsonable(reps[0]), out, indent=1)
            out.write("\n")
        else:
            render_text(reps[0], out, show_intervals=not args.no_table)
        return 0
    cmp = compare(reps[0], reps[1])
    if args.json:
        doc = {"old": {"summary": reps[0]["summary"], "medians": reps[0]["medians"], "drops": reps[0]["drops"]},
               "new": {"summary": reps[1]["summary"], "medians": reps[1]["medians"], "drops": reps[1]["drops"]},
               "compare": cmp}
        json.dump(_jsonable(doc), out, indent=1)
        out.write("\n")
    else:
        for r in reps:
            render_text(r, out, show_intervals=not args.no_table)
        render_compare(cmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
