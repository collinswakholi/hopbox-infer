"""Black-box checks for the portable exe. Only the verifier uses Python."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def rows(folder):
    with (folder / "Features.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def exercise(exe, dest, device, refine=False):
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PATH=os.environ["SystemRoot"] + r"\System32",
               HOPBOX_STATE_ROOT=str(dest / "state"))
    check = subprocess.run([exe, "--diagnose"], env=env, check=True,
                           cwd=dest, capture_output=True)
    print(check.stdout.decode("utf8").encode("ascii", "replace"), flush=True)
    t = time.perf_counter()
    worker = subprocess.Popen([exe, "--worker"], env=env, cwd=dest,
                              stdout=subprocess.PIPE, stdin=subprocess.PIPE)
    def send(cmd):
        worker.stdin.write(json.dumps(cmd).encode() + b"\n")
        worker.stdin.flush()

    assert json.loads(worker.stdout.readline()) == "Ready"
    print("Ready in", round(time.perf_counter() - t, 3), flush=True)
    canon = sorted((ROOT / "Data/119CANON").glob("*.JPG"))
    other = sorted((ROOT / "Data/Final_2048_all/train/images").glob("*.jpg"))
    output = []
    def run(name, paths, *, ok=True, stop=False, mode="batch", cfg=None,
            target=None, **settings):
        start = time.perf_counter()
        out = target or dest / name
        opts = dict(device=device, qr="off", calibration=cfg)
        if refine:
            opts["refine"] = True
        opts.update(settings)
        job = dict(mode=mode, photos=list(map(str, paths)), output=str(out), settings=opts)
        send({"Run": job})
        log = []
        while True:
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError((name, worker.poll(), log))
            event = json.loads(line)
            if "Log" in event:
                log.append(event["Log"])
            if "Preview" in event:
                log.append(event["Preview"]["summary"])
            if "Progress" in event and stop and (stop != "pending" or event["Progress"][0] > 0):
                send("Stop")
                stop = False
            if "Finished" in event:
                break
        sec = time.perf_counter() - start
        result = event["Finished"]
        data = dict(name=name, seconds=sec, job=job, log=log, result=result)
        output.append(data)
        if name.startswith("warm") and shutil.which("nvidia-smi"):
            data["board_mib_after_job"] = subprocess.check_output([
                "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
            ]).decode().strip()
        (dest / "observations.json").write_text(json.dumps(output, indent=2))
        print(name, round(sec, 2), result["message"].encode("ascii", "replace"), flush=True)
        assert result["ok"] == ok, result
        return data
    try:
        c = dict(width_mm=10)
        if refine:
            preview = run("grabcut", canon[:1], mode="detections")
            assert "GrabCut 10/10" in preview["log"][-1]
            original = run("original", canon[:1], refine=False)
            enabled = run("refined", canon[:1])
            assert not any("GrabCut" in line for line in original["log"])
            assert any("GrabCut 10/10" in line for line in enabled["log"])
            a, b = [rows(dest / x / "119CANON") for x in ("original", "refined")]
            assert len(a) == len(b) == 10 and list(a[0]) == list(b[0])
            assert all(x["ID"] == y["ID"] for x, y in zip(a, b))
            assert any(x["RP_Area"] != y["RP_Area"] for x, y in zip(a, b))
            run("no-outlines", canon[:1], outlines=False)
            assert b == rows(dest / "no-outlines" / "119CANON")
            run("reset", canon[:1], refine=False)
            assert a == rows(dest / "reset" / "119CANON")
        run("duplicate", [canon[0]] * 2, ok=False)
        run("ambiguous-folder", [canon[0], dest/"119CANON"/"a.jpg"], ok=False)
        bad = dest / "corrupt.jpg"
        bad.write_bytes(b"not a jpeg")
        run("corrupt", [bad])
        blank = dest / "blank.bmp"
        payload = bytes([125]) * (1024 * 768 * 3)
        blank.write_bytes(struct.pack("<2sIHHIIiiHHIIiiII", b"BM", 54+len(payload), 0, 0,
                                      54, 40, 1024, 768, 1, 24, 0, len(payload), 0, 0, 0, 0)
                          + payload)
        missing = run("missing-chart", [blank], cfg=c)
        assert "1 missing chart" in missing["result"]["message"]
        assert not list((dest / "missing-chart").glob("*"))
        run("invalid-reference", canon[:1], cfg=dict(c, reference=str(bad)), ok=False)
        run("write-error", canon[:1], target=bad, ok=False)
        for name, when in [("stopped", True), ("stopped-pending", "pending")]:
            cancelled = run(name, canon[:4], stop=when, ok=False)
            assert cancelled["result"]["message"] == "Stopped"
            assert not list((dest/name).glob("*"))
        for n in [24, 12]:
            preview = run("preview" + str(n), canon[:1], mode="chart",
                          cfg=dict(c, minimum=n))
            assert ("No scale" in preview["log"][-1]) == (n == 24)
        run("minimum", canon[:1], cfg=dict(c, minimum=25))
        folder = dest/"minimum"/"119CANON"
        rejected = rows(folder)
        assert len(rejected) == 10 and len(rejected[0]) == 143
        assert all(r["RP_Area"] and r["Valid_patches"] and not r["RP_Area_mm2"]
                   and not r["mm_per_px"] for r in rejected)
        before = (folder/"Features.csv").read_bytes()
        run("existing", canon[:1], target=folder.parent, ok=False)
        assert before == (folder/"Features.csv").read_bytes()
        run("grouped",canon[:1],cfg=dict(c, minimum=25),csv_order="grouped")
        grouped = rows(dest/"grouped"/"119CANON")
        assert grouped == rejected
        assert list(grouped[0])[3:5] == ["RP_Area_mm2","RP_Perimeter_mm"]
        ref = dest / "reference.jpg"
        shutil.copyfile(canon[0], ref)
        shared = dict(c, reference=str(ref))
        run("reference", canon[:3], batch_size=2, cfg=shared)
        calibrated = rows(dest/"reference"/"119CANON")
        assert len(calibrated) == 30
        assert len({r["mm_per_px"] for r in calibrated}) == 1
        for r in calibrated:
            assert r["Calibration_status"] == "OK"
            assert math.isclose(float(r["RP_Area_mm2"]), float(r["RP_Area"]) * float(r["mm_per_px"])**2)
            assert float(r["RP_Major_axis_length_mm"]) >= float(r["RP_Minor_axis_length_mm"])
        ref.write_bytes(b"invalid")
        run("replaced", canon[:1], cfg=shared, ok=False)
        run("independent", canon[:1], cfg=dict(c, height_mm=11, independent=True))
        r = rows(dest/"independent"/"119CANON")[0]
        assert r["RP_Area_mm2"] and not r["mm_per_px"] and r["mm_per_px_height"]
        cases = [other[i] for i in (0, 50, 150, 200, 251, 450)]
        run("additional", cases, batch_size=4, cfg=c)
        run("zoom", [other[0], other[150]], batch_size=2, cfg=dict(c, reference=str(other[0])))
        zoom = rows(dest/"zoom"/"images")
        assert any("3%" in r["Calibration_status"] and r["RP_Area"] and not r["RP_Area_mm2"] for r in zoom)
        source = dest / "mixed-input"
        source.mkdir()
        mixed = [Path(shutil.copyfile(f, source / f.name)) for f in (canon[0], other[0], other[150])]
        run("mixed", mixed, batch_size=2, cfg=dict(c, reference=str(canon[0])))
        results = rows(dest/"mixed"/source.name)
        assert any("dimensions" in r["Calibration_status"] for r in results)
        assert list(dict.fromkeys(r["Image_name"] for r in results)) == [p.name for p in mixed]
        for i in range(3):
            run("warm" + str(i), canon, qr="qr_ocr", cfg=c,
                csv_order="grouped" if i == 1 else "original")
            result = rows(dest / ("warm" + str(i)) / "119CANON")
            assert len(result) == 110 and len(result[0]) == 143
            assert all(row["CC_model"] == "rpcc2" for row in result)
            assert list(result[0])[3] == ("RP_Area_mm2" if i == 1 else "RP_Area")
            assert all(r["Calibration_status"] == "OK" for r in result)
            if i:
                assert result == rows(dest / "warm0" / "119CANON")
    finally:
        if worker.poll() is None:
            send("Shutdown")
        worker.wait(timeout=30)
    assert worker.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="dml:1")
    parser.add_argument("--refine", action="store_true", help="Exercise optional GrabCut refinement")
    args = parser.parse_args()
    exercise(args.exe.resolve(), args.out.resolve(), args.device, args.refine)
