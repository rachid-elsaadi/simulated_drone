"""Render the project demo video: docs/demo_video.mp4 (1280x720, 30 fps, ~80 s).

Scenes
  1. title card
  2. Sprint 1  drone flying the square mission (3D viewer, chase camera)
  3. Sprint 2  circle with the passive-radar view, then the 2 km radial run
  4. Sprint 3  PID vs observer vs AI in storm conditions (animated comparison)
  5. results card

Needs (only for making the video, not for the simulator):
  pip install playwright && playwright install chromium     plus ffmpeg on the PATH
Run after run_sprint1.py, run_sprint2.py, evaluate_ai.py and make_viewer.py --no-open.
"""
import asyncio
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
RES = ROOT / "results"
OUT = ROOT / "docs" / "demo_video.mp4"
W, H, FPS = 1280, 720, 30
ENC = ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS)]
BG, FG, MUTED, ACCENT = "#0f1720", "#e8eef4", "#8fa3b8", "#4da3ff"


def ffmpeg_pipe(out, fade_in=0.5, fade_out=0.5, duration=None, codec="mjpeg"):
    vf = [f"fade=in:st=0:d={fade_in}"] if fade_in else []
    if fade_out and duration:
        vf.append(f"fade=out:st={duration - fade_out:.3f}:d={fade_out}")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", codec, "-framerate", str(FPS), "-i", "-"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    return subprocess.Popen(cmd + ENC + [str(out)], stdin=subprocess.PIPE)


def finish(proc, tmp, final):
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {final}")
    tmp.rename(final)


# ------------------------------------------------------------------ cards
def card(path, title, lines=(), kicker=""):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    n_title = title.count("\n") + 1
    block = (0.06 if kicker else 0) + 0.105 * n_title + 0.05 + 0.065 * len(lines)
    top = 0.5 + block / 2 - (0.06 if kicker else 0)
    if kicker:
        fig.text(0.08, top + 0.05, kicker, color=ACCENT, fontsize=20, weight="bold", va="bottom")
    fig.text(0.08, top, title, color=FG, fontsize=40, weight="bold", va="top", linespacing=1.15)
    y = top - 0.105 * n_title - 0.05
    for line in lines:
        fig.text(0.08, y, line, color=MUTED, fontsize=19, va="top")
        y -= 0.065
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def still(png, out, seconds):
    tmp = out.with_name(out.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(png), "-vf",
                    f"format=yuv420p,loop=-1:1,trim=duration={seconds},fade=in:st=0:d=0.5,"
                    f"fade=out:st={seconds - 0.5}:d=0.5"] + ENC + [str(tmp)], check=True)
    tmp.rename(out)


# ------------------------------------------------------------------ 3D viewer footage
async def film_viewer(shots, workdir):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        args = ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"]
        try:
            browser = await p.chromium.launch(args=args)
        except Exception:                                   # no bundled Chromium: use installed Chrome
            browser = await p.chromium.launch(channel="chrome", args=args)
        page = await browser.new_page(viewport={"width": W, "height": H})
        await page.goto((RES / "viewer.html").resolve().as_uri())
        await page.wait_for_function("window.__viewer !== undefined")
        await page.evaluate("__viewer.manual(); document.getElementById('help').style.display='none'")
        for shot in shots:
            await page.evaluate(f"__viewer.load('{shot['mission']}'); __viewer.camera('{shot['camera']}')")
            await page.evaluate("""cap => { let c = document.getElementById('cap');
                if (!c) { c = document.createElement('div'); c.id = 'cap'; document.body.appendChild(c); }
                c.style.cssText = 'position:fixed;left:50%;top:84px;transform:translateX(-50%);background:rgba(15,23,32,.85);'
                  + 'color:#e8eef4;font:600 20px system-ui,sans-serif;padding:8px 18px;border-radius:8px;border:1px solid rgba(255,255,255,.15)';
                c.textContent = cap; }""", shot["caption"])
            t0, t1, speed = shot["t0"], shot["t1"], shot["speed"]
            n = int((t1 - t0) / speed * FPS)
            final = workdir / f"{shot['name']}.mp4"
            tmp = final.with_name(final.stem + ".part.mp4")
            proc = ffmpeg_pipe(tmp, duration=n / FPS)
            for i in range(n):
                await page.evaluate(f"__viewer.render({t0 + i * speed / FPS}, {1 / FPS})")
                proc.stdin.write(await page.screenshot(type="jpeg", quality=92))
            finish(proc, tmp, final)
            print(f"  filmed {shot['name']} ({n} frames)")
        await browser.close()


# ------------------------------------------------------------------ Sprint 3 comparison animation
def read_log(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        d = np.array([[float(x) for x in row] for row in r])
    c = {n: i for i, n in enumerate(head)}
    return {k: d[:, [c[f"{k}_{a}"] for a in "xyz"]] for k in ("pos",)} | {
        "ref": d[:, [c["ref_x"], c["ref_y"], c["ref_z"]]], "t": d[:, c["t"]], "seg": d[:, c["segment"]]}


def comparison(out, path="figure_eight", cond="windy", t0=41.0, t1=106.0, speed=4.0, magnify=15):
    names = [("PID", "pid", "#9aa0a6"), ("PID + observer", "pid_observer", "#e37400"),
             ("PID + observer + AI", "pid_observer_ai", ACCENT)]
    logs = [(n, read_log(RES / "sprint3" / f"{path}_{cond}_{key}_flight.csv"), col) for n, key, col in names]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.04, 0.1, 0.5, 0.68], facecolor=BG)
    ax2 = fig.add_axes([0.62, 0.14, 0.35, 0.52], facecolor=BG)
    fig.text(0.04, 0.92, "Sprint 3 · AI disturbance compensator", color=ACCENT, fontsize=15, weight="bold")
    fig.text(0.04, 0.865, "Figure-eight (never seen in training): 4 m/s wind + gusts, +0.15 kg payload, 10% battery sag",
             color=FG, fontsize=15)
    ref = logs[0][1]["ref"]
    for _, l, _ in logs:                                   # exaggerate deviations so centimetres show at 70 m scale
        l["pos"] = l["ref"] + magnify * (l["pos"] - l["ref"])
        l["err_scale"] = 100.0 / magnify
    dt0 = logs[0][1]["t"][1] - logs[0][1]["t"][0]
    a0, a1 = int(t0 / dt0), int(t1 / dt0)
    ax.plot(ref[a0:a1, 0], ref[a0:a1, 1], "--", color="#5b6b7c", lw=1)
    fig.text(0.04, 0.06, f"Top view: deviation from the planned path magnified {magnify}x", color=MUTED, fontsize=12)
    ax.set_aspect("equal"); ax.axis("off")
    pad = 6
    ax.set_xlim(ref[a0:a1, 0].min() - pad, ref[a0:a1, 0].max() + pad); ax.set_ylim(ref[a0:a1, 1].min() - pad, ref[a0:a1, 1].max() + pad)
    for s in ax2.spines.values():
        s.set_color("#3a4654")
    ax2.tick_params(colors=MUTED)
    ax2.set_xlabel("time [s]", color=MUTED); ax2.set_ylabel("distance from planned path [cm]", color=MUTED)
    ax2.set_xlim(t0, t1)
    dt = logs[0][1]["t"][1] - logs[0][1]["t"][0]
    i0, i1 = int(t0 / dt), int(t1 / dt)
    emax = max(l["err_scale"] * np.linalg.norm(l["pos"][i0:i1] - l["ref"][i0:i1], axis=1).max() for _, l, _ in logs)
    ax2.set_ylim(0, emax * 1.1); ax2.grid(color="#26323f")
    trails, dots, curves, labels = [], [], [], []
    for j, (n, l, col) in enumerate(logs):
        trails.append(ax.plot([], [], color=col, lw=1.6)[0])
        dots.append(ax.plot([], [], "o", color=col, ms=9)[0])
        curves.append(ax2.plot([], [], color=col, lw=1.4)[0])
        labels.append(fig.text(0.62, 0.78 - j * 0.04, "", color=col, fontsize=14, weight="bold"))
    ax.set_zorder(1)
    n = int((t1 - t0) / speed * FPS)
    tmp = out.with_name(out.stem + ".part.mp4")
    proc = ffmpeg_pipe(tmp, duration=n / FPS, codec="png")
    for f in range(n):
        t = t0 + f * speed / FPS
        k = int(t / dt)
        for j, (name, l, col) in enumerate(logs):
            a = max(i0, k - int(20 / dt))
            trails[j].set_data(l["pos"][a:k:5, 0], l["pos"][a:k:5, 1])
            dots[j].set_data([l["pos"][k, 0]], [l["pos"][k, 1]])
            e = l["err_scale"] * np.linalg.norm(l["pos"][i0:k:10] - l["ref"][i0:k:10], axis=1)
            curves[j].set_data(l["t"][i0:k:10], e)
            rms = np.sqrt(np.mean(e ** 2)) if len(e) else 0
            labels[j].set_text(f"{name}: {rms:4.1f} cm RMS so far")
        fig.canvas.draw()
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        proc.stdin.write(buf.getvalue())
    plt.close(fig)
    finish(proc, tmp, out)
    print(f"  rendered comparison ({n} frames)")


def main():
    summ = json.loads((RES / "sprint3" / "benchmark_summary.json").read_text())
    s2 = json.loads((RES / "sprint2" / "summary.json").read_text())
    OUT.parent.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="video_"))
    print(f"Working in {work}")
    cards = [
        ("00_title", "Simulated Drone Flights\nas Radar Test Targets", ["RF, Radar & Wireless programme",
         "6-DOF drone simulation · flight-path library · passive radar · AI control"], "PROJECT DEMO"),
        ("10_s1", "Drone simulation", ["6-DOF quadrotor physics, motor lag, drag, wind",
         "Cascaded PID flight controller · waypoint missions"], "SPRINT 1"),
        ("20_s2", "Flight paths + passive radar", ["10 radar-test paths: circles, loops, helix, racetrack ...",
         "DVB-T passive radar: bistatic range, Doppler, SNR, detection"], "SPRINT 2"),
        ("30_s3", "AI disturbance compensator", ["Neural network learns what the controller will get wrong",
         "Trained in the loop (DAgger), tested on 9 unseen paths"], "SPRINT 3"),
    ]
    for name, title, lines, kicker in cards:
        card(work / f"{name}.png", title, lines, kicker)
        still(work / f"{name}.png", work / f"{name}.mp4", 3.0 if name != "00_title" else 4.0)

    import csv as _csv
    rows = list(_csv.DictReader(open(RES / "sprint3" / "benchmark.csv")))
    d = {(r["path"], r["condition"], r["controller"]): float(r["rms_error_cm"]) for r in rows}
    paths = sorted({r["path"] for r in rows})
    gain = lambda c: [100 * (1 - d[(p, c, "PID + observer + AI")] / d[(p, c, "PID + observer")]) for p in paths]
    g = gain("calm") + gain("windy")
    n_tests = len(list((ROOT / "tests").glob("test_*.py")))
    res_lines = [
        "Sprint 1: 5 missions flown and landed, 1-12 cm average path error",
        "Sprint 2: moving drone detected in 67-96% of radar looks; a hovering drone in 0%",
        f"Sprint 3: AI beats the classical observer on all {len(paths)} unseen paths in calm and wind",
        f"   ({min(g):.0f}-{max(g):.0f}% less error); in storms the two are level",
        f"PID alone in a storm: {summ['storm']['PID']['mean_rms_error_cm']:.0f} cm average error  ->  "
        f"with disturbance handling: {summ['storm']['PID + observer + AI']['mean_rms_error_cm']:.0f} cm"]
    card(work / "90_results.png", "Results", res_lines, "SUMMARY")
    still(work / "90_results.png", work / "90_results.mp4", 6.0)

    shots = [
        dict(name="11_square", mission="square", camera="chase", t0=2, t1=62, speed=5,
             caption="Sprint 1 · square mission, chase camera"),
        dict(name="21_circle", mission="circle", camera="orbit", t0=25, t1=130, speed=7,
             caption="Sprint 2 · circle: echo line green = detected, red = missed"),
        dict(name="22_radial", mission="radial_out_back", camera="orbit", t0=45, t1=330, speed=22,
             caption="Sprint 2 · 2 km run: detection fades with range"),
    ]
    asyncio.run(film_viewer(shots, work))
    comparison(work / "31_compare.mp4")

    order = ["00_title", "10_s1", "11_square", "20_s2", "21_circle", "22_radial", "30_s3", "31_compare", "90_results"]
    (work / "list.txt").write_text("".join(f"file '{work / (o + '.mp4')}'\n" for o in order))
    tmp = OUT.with_name("demo_video.part.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                    "-c", "copy", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.rename(OUT)
    shutil.rmtree(work, ignore_errors=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
