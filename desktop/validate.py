"""Compare an isolated desktop build against the frozen local CPU/NVIDIA CSVs.
Run with the source validation environment. Nothing here ships with the GUI.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
BASE = ROOT / "validation/public-release-vm-remaining-1.0.0/gpu"
PHOTOS = sorted((ROOT / "Data/119CANON").glob("*.JPG"))
FROZEN_CCM = {
    "cpu": BASE / "results/cpu-smoke/119CANON/Features.csv",
    "dml:1": BASE / "control/reference.csv",
}


def vram(stop,peak):
    # Aggregate board use, for comparison on an otherwise idle NVIDIA adapter.
    while not stop.is_set():
        value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'])
        peak[1]=max(peak[1],int(value.splitlines()[0]))
        stop.wait(.35)

def monitor(pid,stop,peak):
    while not stop.wait(.15):
        try:
            parent=psutil.Process(pid)
            rss=sum(p.memory_info().rss for p in [parent,*parent.children(recursive=True)] if p.is_running())
            peak[0]=max(peak[0],rss)
        except psutil.Error: pass


def timed_run(command, log_path, measure_vram):
    stop = threading.Event()
    peak = [0, 0]
    with log_path.open("wb") as log:
        start = time.perf_counter()
        with subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        ) as process:
            monitors = [threading.Thread(target=monitor, args=(process.pid, stop, peak))]
            if measure_vram:
                monitors.append(threading.Thread(target=vram, args=(stop, peak)))
            for thread in monitors:
                thread.start()
            try:
                code = process.wait()
                elapsed = time.perf_counter() - start
            finally:
                stop.set()
                for thread in monitors:
                    thread.join()
    if code:
        raise RuntimeError(f"Exit code {code}, see {log_path}")
    return elapsed, peak


def legacy(output,device,batch,method):
    from hopbox.pipeline import Runner,RunOptions
    runner=Runner()
    try:
        opts=RunOptions(output_dir=output,device=device,device_choice=device,batch_size=batch,cc_models=[method])
        runner.batch([PHOTOS[0].parent],opts,print,lambda:False)
    finally: runner.close()

def read_features(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(columns) != 118 or len(set(columns)) != 118:
            raise ValueError(f"Expected 118 unique column names in {path}")
        rows = list(reader)
    if len(rows) != 110 or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Expected 110 complete rows in {path}")
    return rows


def check(csv_path, reference):
    old, new = read_features(reference), read_features(csv_path)
    if list(old[0]) != list(new[0]):
        raise ValueError(f"Column order differs from {reference}")
    errors={}; maxima={}; changed=set()
    for x,y in zip(old,new):
        for key,value in x.items():
            if value==y[key]: continue
            try:
                v,z=float(value),float(y[key])
                diff=abs(v-z)
                if diff:
                    changed.add(key)
                    maxima[key]=max(maxima.get(key,0.),diff)
                if key not in ('ID','Image_name','QR_info','CC_model') and math.isclose(v,z,abs_tol=1e-10,rel_tol=1e-11): continue
            except ValueError:pass
            errors[key]=errors.get(key,0)+1
    return dict(rows=len(new),columns=len(new[0]),changed=sorted(changed),max_abs=max(maxima.values(),default=0.),errors=errors)

def contours(path,device):
    import numpy as np,cv2
    from hopbox.inference.model_adapter import Model
    graph=Model(ROOT/'app/models/portable',device)
    total=masks=0
    for photo in PHOTOS:
        base=graph.predict(str(photo))[0]
        actual=json.loads((path/(photo.name+'.json')).read_text())
        assert len(actual) == len(base.polygons) == len(base.classes)
        for det,cls,poly in zip(actual,base.classes,base.polygons):
            assert cls==det['class'] and np.array_equal(poly,np.array(det['poly'])),(photo.name,cls)
            if det['mask']:
                mask=np.zeros(base.orig_img.shape[:2],dtype=np.uint8)
                cv2.fillPoly(mask,[poly.astype(np.int32)],255)
                x,y,r,b=map(int,det['bbox'])
                digest=hashlib.sha256(mask[y:b,x:r].tobytes()).hexdigest()
                assert digest==det['mask'],(photo.name,cls,'mask')
                masks+=1
            total+=1
    graph.close()
    assert masks==110
    return dict(exact_polygons=total,exact_masks=masks)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--exe',type=Path,default=ROOT/'desktop/target/release/HopBox-Infer.exe')
    parser.add_argument('--device',default='dml:1')
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--method', choices=('ccm', 'rpcc2', 'rpcc3'), default='ccm')
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument('--legacy',action='store_true')
    baseline.add_argument('--baseline-exe',type=Path,
                          help="Alternate with an earlier Rust package and require byte-identical exports")
    parser.add_argument('--ocr-cpu',action='store_true')
    parser.add_argument('--vram',action='store_true')
    parser.add_argument('--contours',action='store_true')
    parser.add_argument('--repeat',type=int,default=1)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--single-legacy',action='store_true')
    a=parser.parse_args()
    if a.single_legacy:
        legacy(a.output,a.device,a.batch,a.method)
        return
    if not __debug__:
        parser.error("Run validation without -O so comparison assertions are enabled")
    if a.repeat < 1:
        parser.error("--repeat must be at least 1")
    if len(PHOTOS) != 11:
        parser.error("Expected the 11 Canon reference photos in Data/119CANON")
    frozen = FROZEN_CCM.get(a.device) if a.method == "ccm" else None
    ref = a.reference or frozen
    if a.reference or not a.legacy:
        if ref is None:
            parser.error("Use --reference or --legacy for this device and color method")
        if not ref.is_file():
            parser.error(f"Missing reference CSV {ref}")
    a.output.mkdir(parents=True,exist_ok=False)
    observations=[]
    baseline_name='baseline' if a.baseline_exe else 'legacy'
    for i in range(a.repeat):
        for original in ([True,False] if a.legacy or a.baseline_exe else [False]):
            tag=(baseline_name if original else 'rust')+str(i)
            out=(a.output/tag).resolve()
            job = dict(
                settings=dict(device=a.device, batch_size=a.batch, method=a.method, ocr_cpu=a.ocr_cpu),
                photos=list(map(str, PHOTOS)), output=str(out), trace=a.contours,
            )
            config = a.output / (tag + ".json")
            config.write_text(json.dumps(job))
            exe = a.baseline_exe if original else a.exe
            command = [exe, "--job", config]
            if original and a.legacy:
                command = [
                    sys.executable, "-B", __file__, "--single-legacy", "--output", str(out),
                    "--batch", str(a.batch), "--device", a.device, "--method", a.method,
                ]
            elapsed, peak = timed_run(command, a.output / (tag + ".log"), a.vram)
            csv_path=out/'119CANON/Features.csv'
            if original and a.legacy and not a.reference:
                ref=csv_path
            results=check(csv_path,ref)
            if a.baseline_exe and not original:
                previous = a.output / ('baseline' + str(i)) / '119CANON'
                for directory in (previous,csv_path.parent):
                    assert len(list(directory.glob('**/*.jpg'))) == 22
                files = [Path('Features.csv'), *(f.relative_to(previous) for f in previous.glob('**/*.jpg'))]
                for relative in files:
                    assert (previous/relative).read_bytes() == (csv_path.parent/relative).read_bytes(), relative
                results['exact_exports'] = len(files)
            if a.legacy and not a.reference and frozen and frozen.is_file():
                results['frozen'] = check(csv_path, frozen)
            if a.contours and not original:results.update(contours(csv_path.parent,a.device))
            record=dict(tag=tag,seconds=elapsed,peak_mib=peak[0]/2**20,photos_per_min=660/elapsed,**results)
            if a.vram:record['board_peak_mib']=peak[1] or None
            observations.append(record)
            print(record,flush=True)
            (a.output/'results.json').write_text(json.dumps(observations,indent=2))
    for prefix in [baseline_name,'rust']:
        rows=[x for x in observations if x['tag'].startswith(prefix)]
        if rows:print(prefix,'median seconds',statistics.median(x['seconds'] for x in rows))
    if any(r['errors'] for r in observations):sys.exit(1)
if __name__=='__main__':main()
