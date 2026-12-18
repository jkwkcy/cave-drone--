"""python trace.py npyTag seed T0 T1 : 1 s trace from a speed_prof recording"""
import sys, numpy as np
g,s,a,b=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4])
A=np.load(f"speed_prof{g}_seed{s}.npy"); M=np.load(f"speed_prof{g}_seed{s}_mode.npy").astype(str)
t=A[:,0]; n=int(round(1/(t[1]-t[0])))
for i in range(0,len(t),n):
    if a<=t[i]<=b: print(f"{t[i]:6.1f} {M[i]:9s} pos {A[i,10:13].round(1)} v {A[i,1:4].round(1)} want {A[i,4:7].round(1)} safe {A[i,7:10].round(1)}")
