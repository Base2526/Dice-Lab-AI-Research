"""Hardware-neutral offline adapter for timestamped sensor exports.
A device-specific acquisition driver must be supplied by the instrument vendor.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np

@dataclass(frozen=True)
class SensorSample:
    device_ns: int
    host_ns: int
    values: tuple[float,...]

@dataclass(frozen=True)
class ClockMap:
    slope: float
    offset_ns: float
    residual_ns: float
    def to_host(self,t): return round(self.slope*t+self.offset_ns)

def fit_clock(device_ns,host_ns):
    x=np.asarray(device_ns,dtype=float);y=np.asarray(host_ns,dtype=float)
    if len(x)<3 or len(x)!=len(y) or np.ptp(x)==0: raise ValueError("Need >=3 paired sync events")
    x0=x.mean();y0=y.mean()
    slope=float(np.dot(x-x0,y-y0)/np.dot(x-x0,x-x0))
    offset=float(y0-slope*x0)
    residual=float(np.sqrt(np.mean((slope*x+offset-y)**2)))
    return ClockMap(slope,offset,residual)

def read_csv(path,channels):
    """CSV columns device_ns,host_ns followed by the named channels."""
    previous=-1
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            t=int(r["device_ns"])
            if t<=previous: raise ValueError("Non-monotonic device timestamps")
            previous=t
            values=tuple(float(r[c]) for c in channels)
            if not np.isfinite(values).all(): raise ValueError("Non-finite sensor value")
            yield SensorSample(t,int(r["host_ns"]),values)
