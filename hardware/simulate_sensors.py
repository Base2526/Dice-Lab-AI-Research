"""Generate explicitly synthetic timestamped IMU data for adapter tests."""
import argparse
import csv
import math
import random


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--seconds",type=float,default=5)
    p.add_argument("--hz",type=int,default=100)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--drift-ppm",type=float,default=20)
    a=p.parse_args()
    if a.seconds<=0 or a.hz<=0: p.error("seconds and hz must be positive")
    rng=random.Random(a.seed)
    with open(a.output,"w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["device_ns","host_ns","ax","ay","az","gx","gy","gz","synthetic"])
        for i in range(int(a.seconds*a.hz)):
            t=i/a.hz
            device=1_000_000_000+round(t*1e9*(1+a.drift_ppm/1e6))
            host=5_000_000_000+round(t*1e9)
            values=[math.sin(2*math.pi*(2+j*.3)*t)+rng.gauss(0,.02) for j in range(6)]
            out.writerow([device,host,*values,"true"])


if __name__=="__main__": main()
