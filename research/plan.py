"""Approximate independent-sample planning; report assumptions explicitly."""
import argparse,math,json
from statistics import NormalDist

def precision(p,margin,confidence=.95):
    if not (0<p<1 and 0<margin<1 and 0<confidence<1): raise ValueError("Invalid inputs")
    z=NormalDist().inv_cdf((1+confidence)/2)
    return math.ceil(z*z*p*(1-p)/(margin*margin))

def power_samples(p0,p1,power=.8,alpha=.05):
    if not (0<p0<p1<1 and .5<power<1 and 0<alpha<.5): raise ValueError("Invalid inputs")
    z=NormalDist()
    return math.ceil(((z.inv_cdf(1-alpha)*math.sqrt(p0*(1-p0))+
        z.inv_cdf(power)*math.sqrt(p1*(1-p1)))/(p1-p0))**2)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--baseline",type=float,default=91/216)
    p.add_argument("--improvement",type=float,default=.05)
    p.add_argument("--margin",type=float,default=.03);p.add_argument("--coverage",type=float,default=.1)
    p.add_argument("--power",type=float,default=.8);p.add_argument("--alpha",type=float,default=.05)
    a=p.parse_args()
    if not 0<a.coverage<=1: p.error("coverage must be in (0,1]")
    n=power_samples(a.baseline,a.baseline+a.improvement,a.power,a.alpha)
    print(json.dumps({"selected_for_one_sided_power":n,"total_at_expected_coverage":math.ceil(n/a.coverage),
        "selected_for_95pct_margin":precision(a.baseline,a.margin),
        "assumptions":"Normal approximation, independent observations, fixed hypothesis. Session clustering increases needs."},indent=2))
