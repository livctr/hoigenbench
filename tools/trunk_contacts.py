"""tools/trunk_contacts.py <run dir> [thr_N]: arm-vs-trunk contact episodes for both arms (links Arm/ForeArm/Hand* vs Hips/Spine*/Chest/UpLeg) + final hand pos"""
import json, sys, numpy as np
rd=sys.argv[1]; thr=float(sys.argv[2]) if len(sys.argv)>2 else 5.0
d=np.load(rd+'/log.npz',allow_pickle=True); m=json.load(open(rd+'/log_meta.json'))
t=d['t']; en=m['entity_names']; L=m['link_names']
cf,ca,cb,cF=d['contact_frame'],d['contact_a'],d['contact_b'],d['contact_force']
nm=lambda i: en[i] if isinstance(i,(int,np.integer)) else str(i)
TR=('Hips','Spine1','Spine2','Chest','LeftUpLeg','RightUpLeg','LeftLeg','RightLeg')
F={}
for j in range(len(cf)):
    a,b=nm(ca[j]),nm(cb[j])
    for x,y in ((a,b),(b,a)):
        for S in ('Left','Right'):
            if x.startswith(S) and any(k in x for k in ('Arm','Hand')) and y in TR:
                F.setdefault((S,x[len(S):]+'-'+y),np.zeros(len(t)))[cf[j]]+=float(cF[j])
for (S,k),f in sorted(F.items()):
    on=f>thr
    if on.any():
        idx=np.nonzero(on)[0]; print(f"{S:5s} {k:22s} peak {f.max():6.1f} N at {t[f.argmax()]:.2f}s; >{thr:g} N for {on.sum()*(t[1]-t[0]):.2f}s ({t[idx[0]]:.2f}..{t[idx[-1]]:.2f}); >50 N for {(f>50).sum()*(t[1]-t[0]):.2f}s")
for S in ('Left','Right'):
    i=L.index(S+'Hand'); print(S,'hand start',np.round(d['link_pos'][0,i],3).tolist(),'end',np.round(d['link_pos'][-1,i],3).tolist(), 'dist mm', round(1e3*float(np.linalg.norm(d['link_pos'][-1,i]-d['link_pos'][0,i])),1))
print('t end', round(float(t[-1]),2))
