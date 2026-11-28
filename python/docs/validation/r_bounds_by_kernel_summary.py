import csv, sys, collections
rows=[]
for fn in sys.argv[1:]:  # one or more csv files of r_bounds_by_kernel.py
    for r in csv.DictReader(open(fn)):
        r.setdefault("method","0"); r["mode"]={"default":"old","rate":"new"}.get(r["mode"],r["mode"]); rows.append(r)
for r in rows:
    if r.get("error"): print("ERROR", r["series"], r["end"], r["flag1"], r["mode"], r["error"])
P=collections.defaultdict(dict)
for r in rows:
    if not r.get("error"): P[(r["flag1"], r["method"] or "0", r["series"], int(r["end"]))][r["mode"]]=r
f=lambda r,k: float(r[k]); M={"0":"LSQ","1":"Poisson","3":"NB"}
print("model     method   series              end    first  old rLB |      AICc old ->        new |        r old -> new      | K/cases old -> new | n old->new |  fit MAE old -> new   | fc MAE old -> new   | secs old/new")
for k in sorted(P):
    p=P[k]
    if len(p)<2: print("unpaired", k, list(p)); continue
    D,N=p["old"],p["new"]
    print("%-9s %-8s %-18s %4d %8.0f %8.3g | %13.1f -> %13.1f | %10.4g -> %-9.4g | %6.3f -> %6.3f | %s -> %s | %8.0f -> %8.0f | %8.0f -> %8.0f | %s/%s%s" % (
        {"3":"logistic","4":"Richards"}[k[0]], M[k[1]], k[2], k[3], f(D,"y0"), f(D,"rLB"), f(D,"aicc"), f(N,"aicc"), f(D,"r"), f(N,"r"),
        f(D,"K")/f(D,"cases"), f(N,"K")/f(N,"cases"), D["n"], N["n"], f(D,"fit_mae"), f(N,"fit_mae"), f(D,"fc_mae"), f(N,"fc_mae"), D["secs"], N["secs"],
        ("  a %.3g -> %.3g" % (f(D,"a"), f(N,"a"))) if k[0]=="4" else ""))
