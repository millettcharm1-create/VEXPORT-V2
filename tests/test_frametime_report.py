"""Synthetic tests for tools/frametime_report.py.

Every log here is written by hand in the test, line by line: frame lines, their companion lines, ANSI colour codes,
a menu interval and drop intervals. No game data, no real log.

Run:
    python -I tests/test_frametime_report.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import frametime_report as F  # noqa: E402

BASE = datetime(2026, 11, 30, 18, 30, 0, tzinfo=timezone.utc)


def ts(sec):
    return (BASE + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def line(sec, target, msg, level="INFO"):
    """One log line the way the tracing formatter colours it."""
    colour = {"INFO": "32", "WARN": "33"}[level]
    return ("\x1b[2m%s\x1b[0m \x1b[%sm %s\x1b[0m \x1b[2m%s\x1b[0m\x1b[2m:\x1b[0m %s\n"
            % (ts(sec), colour, level, target, msg))


def frame(sec, fps, ms, draws, prep=20.0, copies=8.0, copies_mb=50.0):
    return line(sec, "vexport_gpu::host",
                "%.1f fps, %.1f ms/frame (%.1f preparing: copies %.1f ms %.1f MB, textures 1.0 ms 30.0 MB; "
                "0.5 on the GPU; 6.0 copying back 1.0 MB), %d draws/frame, dropped 0 without a host pipeline; "
                "twin copies per frame: 9.9 into depth textures" % (fps, ms, prep, copies, copies_mb, draws))


def per_second(sec, lists=12.0, refr=5.0, guard=1.0, busy=80, waited=45.0, under=0, looks=1, free=4000):
    """The block the host writes about once a second."""
    return "".join([
        line(sec, "vexport_gpu::residency",
             "memory, the PC's (residency), since the start: %d looks a second apart, %d under pressure "
             "(%d of them with more than 4 GiB left to commit: by physical memory alone), 0 with less than "
             "1.5 GiB left to commit; the least seen: %d MB of physical memory free, 20000 MB left to commit; "
             "allocations failed for want of memory 0; now not under pressure" % (looks, under, under, free)),
        line(sec, "vexport_gpu::queue::behind",
             "frames waited from the title's present to ours: %.1f ms on average, the longest %.1f ms (12 presents)"
             % (waited, waited * 2)),
        line(sec, "vexport_gpu::host",
             "the card's clock per frame: nothing of ours queued 9.0 ms (the card about %d%% busy by this count), "
             "the submitting thread stood waiting for the card 0.1 ms" % busy),
        line(sec, "vexport_gpu::host",
             "preparing per frame, the submitting thread: 3.0 ms asking the write watch (0.1 of them finding what "
             "to ask), 1.2 putting the title's bytes under flights' writes, %.1f in the lists' steps (refreshes "
             "%.1f in 30 flushes of 9000, 8000 of them known to copy nothing; the refreshes before copies among "
             "them)" % (lists, refr)),
        line(sec, "vexport_gpu::host",
             "asking about title memory per frame, all threads: 300 kernel askings over 1900 MB (3.0 ms, 0 pages "
             "found written); 400 blocks made read-only, 10 opened by ourselves; %.1f ms waiting for the guards, "
             "4.0 ms changing protections; pages taken for the card" % guard),
    ])


def copystat(sec, faults=1500, free=4000):
    """The block written right after a frame line."""
    return "".join([
        line(sec, "vexport_gpu::copystat",
             "the guards held alone, per frame: 0.20 ms a frame in all; watch.rs:1 0.10 ms in 50.0; "
             "remaps without them held alone 610.5 a frame, with 3.0 (VEXPORT_REMAP_QUICK)"),
        line(sec, "vexport_gpu::copystat",
             "copies per frame: 20.0 submissions; 7 title copies 0.0 MB; 8 refreshes 170.0 MB; %d page faults; "
             "400 watches 5.00 ms, 7000.0 MB checked, 6900.0 MB unchanged; 0.0 fallbacks; 300 guard faults; "
             "textures 0.0 MB" % faults),
        line(sec, "vexport_gpu::copystat",
             "memory in blocks (pool): 1152 MB of textures; small buffers (pool): 16 MB of upload buffers (5 MB "
             "held), 2000 MB of shared buffers (1000 MB held)"),
        line(sec, "vexport_gpu::copystat",
             "memory: 25000 MB private (19000 MB of it in memory; the PC has %d MB free and 30000 MB left to "
             "commit); host copies of title memory: 2 alive" % free),
    ])


def sync_cost(sec, shared_up=12.0, faults=40, no_class=False):
    """The sync cost by the console's class (memclass.rs), as the host writes it once a frame line: made-up
    numbers, CPU-only memory with nothing counted."""
    msg = ("sync cost by the console's class per frame (memclass.rs; up refreshed, ro made read-only, ww write-watch "
           "asked, back landed/fetched): CPU only: none; GPU read-only: 3 copies 38 MB, up 0.5 MB 0.04 ms, 2 faults, "
           "ro 0.1 MB, ww 4.0 MB, back 0.0/0.0 MB 0 pieces; write-combined: 20 copies 900 MB, up 3.0 MB 0.30 ms, "
           "10 faults, ro 0.0 MB, ww 50.0 MB, back 0.2/1.5 MB 3 pieces; shared: 120 copies 2400 MB, up %.1f MB "
           "1.50 ms, %d faults, ro 2.5 MB, ww 300.0 MB, back 6.0/40.0 MB 90 pieces" % (shared_up, faults))
    if no_class:
        msg += "; in no class: 1 copies 4 MB, up 0.1 MB 0.01 ms, 0 faults, ro 0.0 MB, ww 0.0 MB, back 0.0/0.0 MB 0 pieces"
    return line(sec, "vexport_gpu::memclass", msg)


def build_log(fast=False, extra=None):
    """Frame lines at 5 s (menu), 10..35 s (world); drops at 25 s (guard waits) and 35 s (memory). `extra(t)`: more
    lines written after each frame line's copystat block."""
    out = [line(0.0, "vexport_loader::tls", "static TLS redirected index=12")]
    looks = 0
    under = 0
    # (time, fps, ms, draws, per-second overrides, copystat overrides)
    spec = [
        (5.0, 60.0, 16.7, 20, {}, {}),
        (10.0, 30.0, 33.3, 5000, {}, {}),
        (15.0, 30.0, 33.3, 5000, {}, {}),
        (20.0, 30.0, 33.3, 5000, {}, {}),
        (25.0, 10.0, 100.0, 5000, {"guard": 20.0, "refr": 7.0}, {}),
        (30.0, 30.0, 33.3, 5000, {}, {}),
        (35.0, 12.0, 83.3, 6000, {"free": 100, "pressure": True}, {"free": 100}),
    ]
    if fast:
        spec = [(t, fps * 1.5 if fps < 60 else fps, ms / 1.5 if fps < 60 else ms, d, o, c)
                for t, fps, ms, d, o, c in spec]
    prev = 0.0
    for t, fps, ms, draws, over, cover in spec:
        over = dict(over)
        pressure = over.pop("pressure", False)
        # Two per-second blocks inside the interval: 3 s before the frame line and 1 ms before it.
        for st in (t - 3.0, t - 0.001):
            looks += 1
            under += 1 if pressure else 0
            if st > prev:
                out.append(per_second(st, looks=looks, under=under, **over))
        if t == 20.0:
            # The title's own print, no timestamp: in a vehicle from here on.
            out.append("Vexport: player context: InVehicle at 19.50 s (speed 12.0 m/s)\n")
        out.append(frame(t, fps, ms, draws))
        out.append(copystat(t + 0.001, **cover))
        if extra:
            out.append(extra(t))
        out.append(line(t + 0.002, "vexport_gpu::host", "unrelated line with 99.0 fps, in the middle", "WARN"))
        prev = t + 0.002
    return "".join(out)


class FrametimeReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = self.write("play-old.log", build_log())
        self.log_fast = self.write("play-new.log", build_log(fast=True))

    def write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return path

    def test_parse_strips_ansi_and_reads_frame_lines(self):
        p = F.parse_log(self.log)
        self.assertEqual(len(p["frames"]), 7)
        f = p["frames"][1]
        self.assertAlmostEqual(f["t"], 10.0, places=3)
        self.assertEqual(f["fps"], 30.0)
        self.assertEqual(f["ms_frame"], 33.3)
        self.assertEqual(f["draws"], 5000)
        self.assertEqual(f["preparing_ms"], 20.0)
        self.assertEqual(f["copies_ms"], 8.0)
        self.assertEqual(f["copies_mb"], 50.0)
        self.assertEqual(f["textures_mb"], 30.0)
        self.assertEqual(f["gpu_ms"], 0.5)
        self.assertEqual(f["copyback_ms"], 6.0)
        self.assertEqual(f["copyback_mb"], 1.0)
        kinds = {k for _, k, _ in p["companions"]}
        self.assertEqual(kinds, {"residency", "waited", "clock", "preparing", "asking",
                                 "guards_alone", "copies", "blocks", "memory"})
        self.assertEqual(p["contexts"][0][1], "InVehicle")

    def test_companion_fields(self):
        p = F.parse_log(self.log)
        by_kind = {}
        for _, k, v in p["companions"]:
            by_kind.setdefault(k, v)
        self.assertEqual(by_kind["preparing"]["write_watch_ms"], 3.0)
        self.assertEqual(by_kind["preparing"]["list_steps_ms"], 12.0)
        self.assertEqual(by_kind["preparing"]["refreshes_ms"], 5.0)
        self.assertEqual(by_kind["asking"]["kernel_askings"], 300)
        self.assertEqual(by_kind["asking"]["blocks_read_only"], 400)
        self.assertEqual(by_kind["asking"]["guard_wait_ms"], 1.0)
        self.assertEqual(by_kind["asking"]["protect_ms"], 4.0)
        self.assertEqual(by_kind["copies"]["page_faults"], 1500)
        self.assertEqual(by_kind["copies"]["watches_ms"], 5.0)
        self.assertEqual(by_kind["copies"]["checked_mb"], 7000.0)
        self.assertEqual(by_kind["copies"]["guard_faults"], 300)
        self.assertEqual(by_kind["clock"]["card_busy_pct"], 80)
        self.assertEqual(by_kind["waited"]["waited_avg_ms"], 45.0)
        self.assertEqual(by_kind["waited"]["presents"], 12)
        self.assertEqual(by_kind["residency"]["least_free_mb"], 4000)
        self.assertEqual(by_kind["memory"]["private_mb"], 25000)
        self.assertEqual(by_kind["memory"]["resident_mb"], 19000)
        self.assertEqual(by_kind["memory"]["pc_free_mb"], 4000)
        self.assertEqual(by_kind["guards_alone"]["guards_alone_ms"], 0.2)
        self.assertEqual(by_kind["guards_alone"]["remaps_quick"], 610.5)
        self.assertEqual(by_kind["guards_alone"]["remaps_alone"], 3.0)
        self.assertEqual(by_kind["blocks"]["shared_held_mb"], 1000)

    def test_missing_parts_are_tolerated(self):
        path = self.write("short.log", line(0, "vexport_gpu::host", "12.5 fps, 80.0 ms/frame")
                          + line(1, "vexport_gpu::host", "preparing per frame, the submitting thread: nothing")
                          + "not a log line at all\n")
        p = F.parse_log(path)
        self.assertEqual(p["frames"][0]["fps"], 12.5)
        self.assertNotIn("draws", p["frames"][0])
        self.assertEqual(p["companions"][0][2], {})
        rep = F.analyse(path)
        self.assertEqual(rep["summary"]["world_lines"], 0)

    def test_world_menu_split(self):
        rep = F.analyse(self.log)
        s = rep["summary"]
        self.assertEqual(s["frame_lines"], 7)
        self.assertEqual(s["world_lines"], 6)
        self.assertFalse(rep["intervals"][0]["world"])
        self.assertAlmostEqual(s["world_time_s"], 30.0, places=2)
        self.assertAlmostEqual(s["world_fps_median"], 30.0)
        self.assertAlmostEqual(s["world_fps_mean"], (30 * 4 + 10 + 12) / 6.0)
        self.assertLess(s["world_fps_p1"], s["world_fps_p10"] + 1e-9)
        self.assertEqual(s["worst"][0]["fps"], 10.0)
        # 20 s onwards in a vehicle; 10 and 15 s on no known context.
        self.assertGreater(s["world_time_in_vehicle_s"], 19.9)

    def test_attachment_by_interval(self):
        iv, _ = F.build_intervals(F.parse_log(self.log))
        drop = iv[4]                                    # frame line at 25 s
        self.assertAlmostEqual(drop["t"], 25.0, places=3)
        # Both per-second blocks of (20, 25] were averaged; the copystat block just after the line belongs to it.
        self.assertEqual(drop["companions"]["preparing"], 2)
        self.assertEqual(drop["companions"]["copies"], 1)
        self.assertEqual(drop["guard_wait_ms"], 20.0)
        self.assertEqual(drop["refreshes_ms"], 7.0)
        self.assertEqual(iv[3]["guard_wait_ms"], 1.0)
        self.assertEqual(iv[3]["context"], "InVehicle")
        self.assertEqual(iv[1]["context"], "")

    def test_attachment_preceding(self):
        iv, _ = F.build_intervals(F.parse_log(self.log), attach="preceding")
        # Here both blocks of (20, 25] go to the 20 s line, and the 25 s line gets the next interval's.
        self.assertEqual(iv[3]["guard_wait_ms"], 20.0)
        self.assertEqual(iv[3]["companions"]["preparing"], 2)
        self.assertEqual(iv[4]["guard_wait_ms"], 1.0)

    def test_pressure_growth(self):
        iv, _ = F.build_intervals(F.parse_log(self.log))
        self.assertEqual(iv[6]["pressure_new"], 2)
        self.assertEqual(iv[6]["pressure_share"], 1.0)
        self.assertEqual(iv[5]["pressure_new"], 0)
        rep = F.analyse(self.log)
        self.assertEqual(rep["summary"]["pressure_grew_world_intervals"], 1)
        self.assertEqual(rep["summary"]["residency_totals"]["under_pressure"], 2)

    def test_drops_and_causes(self):
        rep = F.analyse(self.log)
        drops = {round(d["t"]): d for d in rep["drops"]}
        self.assertEqual(sorted(drops), [25, 35])
        self.assertEqual(drops[25]["causes"][0]["cause"], "guard waits")
        self.assertAlmostEqual(drops[25]["causes"][0]["ratio"], 20.0)
        self.assertEqual(drops[35]["causes"][0]["cause"], "memory")
        self.assertIn("fps < 15", drops[35]["why"])
        # The ms/frame rule alone: lower the fps floor and both still exceed 1.5x the 33.3 ms median.
        rep2 = F.analyse(self.log, drop_fps=5)
        self.assertEqual(len(rep2["drops"]), 2)
        self.assertEqual(rep2["drops"][0]["why"], ["ms/frame > 1.5x median"])
        rep3 = F.analyse(self.log, drop_fps=11)
        self.assertEqual([round(d["t"]) for d in rep3["drops"] if "fps < 11" in d["why"]], [25])

    def test_text_output(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            F.main([self.log])
        text = buf.getvalue()
        self.assertIn("world fps: mean", text)
        self.assertIn("Drops: 2 world intervals", text)
        self.assertIn("guard waits", text)
        self.assertIn("vehicle", text)
        self.assertNotIn("\x1b", text)
        text.encode("ascii")

    def test_compare(self):
        cmp = F.compare(F.analyse(self.log), F.analyse(self.log_fast))
        rows = {r["key"]: r for r in cmp["medians"]}
        self.assertAlmostEqual(rows["fps"]["old"], 30.0)
        self.assertAlmostEqual(rows["fps"]["new"], 45.0)
        self.assertAlmostEqual(rows["fps"]["diff"], 15.0)
        self.assertAlmostEqual(rows["fps"]["pct"], 50.0)
        self.assertAlmostEqual(rows["page_faults"]["pct"], 0.0)

    def test_cli_compare_and_json(self):
        script = os.path.join(TOOLS_DIR, "frametime_report.py")
        r = subprocess.run([sys.executable, "-I", script, "--compare", self.log, self.log_fast],
                           capture_output=True, text=True, check=True)
        self.assertIn("Comparison", r.stdout)
        self.assertIn("+50.0%", r.stdout)
        r = subprocess.run([sys.executable, "-I", script, self.log, "--json"],
                           capture_output=True, text=True, check=True)
        doc = json.loads(r.stdout)
        self.assertEqual(doc["summary"]["world_lines"], 6)
        self.assertEqual(len(doc["drops"]), 2)
        r = subprocess.run([sys.executable, "-I", script, "--json", self.log, self.log_fast],
                           capture_output=True, text=True, check=True)
        doc = json.loads(r.stdout)
        self.assertIn("compare", doc)
        r = subprocess.run([sys.executable, "-I", script], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_class_cost(self):
        """The sync cost by class: parsed per class ("none" is zeros), attached to its frame line, world medians
        per class (the menu line left out), a table in the text output and the JSON."""
        ups = {5.0: 99.0, 10.0: 10.0, 15.0: 12.0, 20.0: 12.0, 25.0: 30.0, 30.0: 14.0, 35.0: 16.0}
        text = build_log(extra=lambda t: sync_cost(t + 0.003, shared_up=ups[t], faults=int(ups[t]) * 4,
                                                   no_class=t == 30.0))
        path = self.write("classes.log", text)
        parsed = F.parse_log(path)
        costs = [v for _, k, v in parsed["companions"] if k == "class_cost"]
        self.assertEqual(len(costs), 7)
        first = costs[1]
        self.assertEqual(first["cc_cpu_only_copies"], 0.0)
        self.assertEqual(first["cc_cpu_only_refresh_ms"], 0.0)
        self.assertEqual(first["cc_gpu_read_only_alive_mb"], 38.0)
        self.assertEqual(first["cc_write_combined_fetched_mb"], 1.5)
        self.assertEqual(first["cc_shared_refreshed_mb"], 10.0)
        self.assertEqual(first["cc_shared_refresh_ms"], 1.5)
        self.assertEqual(first["cc_shared_guard_faults"], 40.0)
        self.assertEqual(first["cc_shared_watch_asked_mb"], 300.0)
        self.assertEqual(first["cc_shared_landed_mb"], 6.0)
        self.assertEqual(first["cc_shared_pieces"], 90.0)
        self.assertNotIn("cc_no_class_copies", first)
        self.assertEqual(costs[5]["cc_no_class_alive_mb"], 4.0)
        rep = F.analyse(path)
        cc = rep["class_cost"]
        # World intervals 10..35 s: shared refreshed 10, 12, 12, 30, 14, 16 -> median 13; the menu's 99 left out.
        self.assertAlmostEqual(cc["shared"]["refreshed_mb"], 13.0)
        self.assertAlmostEqual(cc["shared"]["guard_faults"], 52.0)
        self.assertEqual(cc["cpu_only"]["copies"], 0.0)
        self.assertEqual(cc["write_combined"]["read_only_mb"], 0.0)
        self.assertEqual(cc["gpu_read_only"]["watch_asked_mb"], 4.0)
        # In no class in one world interval only: its median is of that one.
        self.assertEqual(cc["no_class"]["copies"], 1.0)
        out = io.StringIO()
        F.render_text(rep, out, show_intervals=False)
        text = out.getvalue()
        self.assertIn("Sync cost by the console's memory class (memclass.rs), world medians", text)
        rows = {r.split("  ")[0]: r.split() for r in text.splitlines() if r.startswith(("CPU only", "shared "))}
        self.assertEqual(rows["shared"][1:5], ["120", "2400", "13.0", "1.50"])
        self.assertEqual(rows["CPU only"][2], "0")
        text.encode("ascii")
        # A log without the line: no class figures, no table.
        plain = F.analyse(self.log)
        self.assertEqual(plain["class_cost"], {})
        out = io.StringIO()
        F.render_text(plain, out, show_intervals=False)
        self.assertNotIn("Sync cost", out.getvalue())
        doc = json.loads(json.dumps(F._jsonable(rep)))
        self.assertAlmostEqual(doc["class_cost"]["shared"]["refreshed_mb"], 13.0)

    def test_slow_frames(self):
        """The spike recorder's lines (synthetic numbers): parts with commas in their names, MB and counts beside
        them, the frame before, and the summary's ranking by growth."""
        target = "vexport_gpu::host::spikes"
        text = build_log() + "".join([
            line(40.2, target,
                 "slow frame: 131.4 ms (median 16.7 ms) at 812.3 s: card busy 77.4 ms, submitting thread working "
                 "70.0 ms, preparing 52.0 ms, lists' steps 41.5 ms, copies 18.4 ms 96.5 MB, guard waits, all threads "
                 "7.7 ms, title's present to ours 4.0 ms (1); page faults 15234, draws 6012; free physical memory "
                 "3072 MB"),
            line(40.2, target,
                 "slow frame, the frame before it: 17.0 ms: lists' steps 6.0 ms, copies 2.0 ms 10.0 MB, guard waits, "
                 "all threads 0.5 ms; page faults 900, draws 6000"),
            line(41.0, target,
                 "slow frame: 90.0 ms (median 16.7 ms) at 813.1 s: guard waits, all threads 30.0 ms, lists' steps "
                 "20.0 ms; page faults 200, draws 6100; free physical memory 2500 MB; 3 slow frames before it not "
                 "logged (VEXPORT_SPIKE_MOST)"),
        ])
        path = os.path.join(self.tmp.name, "slow.log")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        parsed = F.parse_log(path)
        self.assertEqual(len(parsed["slow"]), 2)
        first = parsed["slow"][0]
        self.assertEqual(first["ms"], 131.4)
        self.assertEqual(first["parts"]["guard waits, all threads"], 7.7)
        self.assertEqual(first["parts"]["copies"], 18.4)
        self.assertEqual(first["parts"]["title's present to ours"], 4.0)
        self.assertEqual(first["page_faults"], 15234)
        self.assertEqual(first["before"]["parts"]["lists' steps"], 6.0)
        self.assertEqual(parsed["slow"][1]["not_logged"], 3)
        rep = F.analyse(path)
        sl = rep["slow"]
        self.assertEqual(sl["count"], 2)
        self.assertEqual(sl["not_logged"], 3)
        self.assertEqual(sl["free_mb_least"], 2500)
        self.assertEqual(sl["worst"][0]["top"][0], ("lists' steps", 41.5))
        # Grew most over the frame before: the lists' steps (35.5 ms); the wholes come last.
        self.assertEqual(sl["parts"][0]["part"], "lists' steps")
        self.assertTrue(sl["parts"][-1]["whole"])
        self.assertEqual({p["part"]: p["led"] for p in sl["parts"]}["guard waits, all threads"], 1)
        out = io.StringIO()
        F.render_text(rep, out, show_intervals=False)
        self.assertIn("Slow frames (VEXPORT_SPIKES): 2 logged, 3 more not logged", out.getvalue())


if __name__ == "__main__":
    unittest.main()
