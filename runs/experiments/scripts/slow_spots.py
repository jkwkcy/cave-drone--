"""Slow stretches in a speed_prof npy: where, and whether the plan or safety slowed us."""
import sys, numpy as np
G=sys.argv[1]
for s in sys.argv[2:]:
    A=np.load(f"speed_prof{G}_seed{s}.npy"); M=np.load(f"speed_prof{G}_seed{s}_mode.npy").astype(str)
    t=A[:,0]; dt=t[1]-t[0]; v=A[:,1:4]; r=A[:,4:7]; o=A[:,7:10]; p=A[:,10:13]
    vx=np.linalg.norm(v[:,:2],axis=1); rx=np.linalg.norm(r[:,:2],axis=1); ox=np.linalg.norm(o[:,:2],axis=1)
    print("=== seed",s)
    for m in ("explore","return"):
        k=np.char.startswith(M,m); P=p[k][::int(round(.1/dt)) or 1]
        raw=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
        n=int(round(2/.1)); kern=np.ones(n)/n
        S=np.column_stack([np.convolve(P[:,i],kern,'valid') for i in range(3)])
        print(m,f"{k.sum()*dt:.0f}s path {raw:.0f}m, smoothed(2s) {np.linalg.norm(np.diff(S,axis=0),axis=1).sum():.0f}m")
        steep=np.abs(v[:,2])>.7; slow=k&(vx<2.2)
        a=slow&steep; b=slow&~steep&(rx-ox>.3); c=slow&~steep&~(rx-ox>.3)&(rx<2.2); d=slow&~a&~b&~c
        for nme,q in (("vertical",a),("safety",b),("plan slow",c),("accel/turn",d)):
            print(f"   {nme:10s} {q.sum()*dt:5.1f}s  lost vs 2.8: {((1-vx[q]/2.8).clip(0)).sum()*dt:5.1f}s")
    print("10 s windows below 1.4 m/s (3D):")
    w=int(round(10/dt))
    for i in range(0,len(t)-w,w):
        L=np.linalg.norm(np.diff(p[i:i+w:5],axis=0),axis=1).sum()/10
        if L<1.6: print(f"   t={t[i]:.0f} {M[i]} {L:.2f} m/s cmd {rx[i:i+w].mean():.2f}->{ox[i:i+w].mean():.2f} dz {p[i+w-1,2]-p[i,2]:+.1f} pos {p[i].round(0)}")
