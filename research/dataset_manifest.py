"""Create a reproducibility manifest for exported JSONL or ZIP datasets."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def digest(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset"); p.add_argument("--out",default="manifest.json")
    a=p.parse_args()
    path=Path(a.dataset)
    with path.open("rb") as f: checksum=digest(f)
    result={"format":"dice-dataset-manifest-v1","file":path.name,"sha256":checksum}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            entries={}
            for name in sorted(z.namelist()):
                if name.endswith("/"): continue
                with z.open(name) as f: entries[name]={"sha256":digest(f),"bytes":z.getinfo(name).file_size}
            result["entries"]=entries
            lines=z.read("rounds.jsonl").decode("utf-8").splitlines()
    else:
        lines=path.read_text(encoding="utf-8").splitlines()
    rows=[json.loads(line) for line in lines if line.strip()]
    result["rounds"]=len(rows)
    result["feature_versions"]=sorted({r.get("feature_version","unknown") for r in rows})
    result["sessions"]=len({r["session_id"] for r in rows if "session_id" in r})
    Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__": main()
