import re,sys,statistics as st,collections
pat=re.compile(r'(DP\d+) TP\d+ EP\d+\] Decode batch, #running-req: (\d+), #full token: (\d+).*gen throughput \(token/s\): ([\d.]+)')
def load(f):
    d=collections.defaultdict(list)
    with open(f,errors='replace') as fh:
        for line in fh:
            if 'Decode batch' not in line: continue
            m=pat.search(line)
            if m: d[(m.group(1),int(m.group(2)),int(m.group(3)))].append(float(m.group(4)))
    return d
for pair in sys.argv[1:]:
    M=load(pair+'/M/sglang_active_X.log'); C=load(pair+'/C0/sglang_active_X.log')
    rows=[]
    for k in M:
        if k in C and k[1]>=1:
            m=st.median(M[k]); c=st.median(C[k])
            if m>0 and c>0 and m>k[1]*5 and c>k[1]*5:
                # step time = running/throughput (per-rank)
                rows.append((k[2]//k[1],k[1],1e3*k[1]/m,1e3*k[1]/c))
    rows.sort()
    print('==',pair.split('/')[-1],'matched',len(rows))
    bins=collections.defaultdict(list)
    for tok,run,ms_m,ms_c in rows:
        b=(tok//100000)*100
        bins[(b,run)].append((ms_m,ms_c))
    for (b,run),v in sorted(bins.items()):
        mm=st.median(x[0] for x in v); cc=st.median(x[1] for x in v)
        print(f'  tok/req {b}K-{b+100}K run={run} n={len(v)} stepM={mm:.1f}ms stepC0={cc:.1f}ms added={mm-cc:.1f}ms ratio={cc/mm:.3f}')
