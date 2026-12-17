"""trunk_episodes.py <run dir> [thr=30]: every episode of Chest/Spine/Hips vs arm/hand contact above thr N (pair, t0-t1, peak, s above 50 N).
Complements tools/trunk_contacts.py, which lists only the largest peak per pair.
Opt-in (the default output is unchanged, the extra sections follow it):
  --sum-trunk  each limb (R / L arm incl. hand, R / L leg) against Chest + Spine + Hips summed in the same frame
  --legs       thigh-thigh, hand-thigh and forearm-thigh, each side pair summed over its links (hand = palm + fingers);
               also shin-shin and shin vs the opposite thigh (the knee region)
  --furniture  body vs FIXED scene bodies (no joint between them and the world, read from <run>/scene.xml; the floor):
               trunk / neck / head / arm / leg links per link at thr (Hips / thighs on the chair seat and feet / toes on the
               floor excluded; the chair is split into chair(back) / chair(seat) / chair(frame) by the geom nearest the
               contact point), then hand + fingers summed per hand per fixed body at max(thr, 50) N; [..] = geom nearest
               the peak's contact point (and the hand's links' peaks); median = the episode's median force (a
               long episode with a high median is the trunk resting on the backrest, a short spike is an impact). Movable bodies (free / hinged) are skipped and
               listed. Ends with "furniture: N episodes over 70 N, worst X N (pair) at t"."""
import sys, json, numpy as np
FL=[x for x in sys.argv[1:] if x.startswith('--')]; sys.argv=[x for x in sys.argv if not x.startswith('--')]
run=sys.argv[1]; thr=float(sys.argv[2]) if len(sys.argv)>2 else 30.0
z=np.load(run+'/log.npz',allow_pickle=True); m=json.load(open(run+'/log_meta.json')); E=m['entity_names']; t=z['t']
cf,ca,cb,F=z['contact_frame'],z['contact_a'],z['contact_b'],z['contact_force']
T=('Chest','Spine','Hips'); A=('Arm','Hand')
d={}
for i in range(len(cf)):
    a,b=E[int(ca[i])],E[int(cb[i])]
    if (any(x in a for x in T) and any(x in b for x in A)) or (any(x in b for x in T) and any(x in a for x in A)):
        k='|'.join(sorted((a,b))); d.setdefault(k,np.zeros(len(t)))[int(cf[i])]+=float(F[i])
dt=float(np.median(np.diff(t)))
def _extra():
    L=set(m.get('link_names',E)); ds,dl={},{}
    def part(n):
        for S in ('Right','Left'):
            if n.startswith(S):
                r=n[len(S):]
                if r.startswith('Hand'): return S[0],'hand'
                if r in ('Shoulder','Arm'): return S[0],'upperarm'
                if r=='ForeArm': return S[0],'forearm'
                if r=='Leg': return S[0],'thigh'
                return S[0],'lowerleg'
        return '','trunk' if any(x in n for x in T) else 'head'
    for i in range(len(cf)):
        a,b=E[int(ca[i])],E[int(cb[i])]
        if a not in L or b not in L: continue
        (sa,pa),(sb,pb)=part(a),part(b); k=None
        if 'trunk' in (pa,pb) and pa!=pb and 'head' not in (pa,pb):
            s_,p_=(sa,pa) if pb=='trunk' else (sb,pb)
            ds.setdefault('%s %s|trunk(sum)'%(s_,'arm' if p_ in ('hand','upperarm','forearm') else 'leg'),np.zeros(len(t)))[int(cf[i])]+=float(F[i])
        if pa=='thigh' and pb=='thigh' and sa!=sb: k='L thigh|R thigh'
        elif 'thigh' in (pa,pb) and (pa in ('hand','forearm') or pb in ('hand','forearm')):
            (s1,p1),(s2,p2)=((sa,pa),(sb,pb)) if pb=='thigh' else ((sb,pb),(sa,pa)); k='%s %s|%s thigh'%(s1,p1,s2)
        sh=[n.endswith('Shin') for n in (a,b)]
        if sa and sb and sa!=sb and any(sh):
            if all(sh): k='L shin|R shin'
            elif 'thigh' in (pa,pb): k='%s shin|%s thigh'%((sa,sb) if sh[0] else (sb,sa))
        if k: dl.setdefault(k,np.zeros(len(t)))[int(cf[i])]+=float(F[i])
    return ds,dl
def _show(title,dd):
    print('-- %s (thr %g N)%s'%(title,thr,'' if any((f>thr).any() for f in dd.values()) else ': none'))
    for k,f in sorted(dd.items()):
        on=f>thr; i=0
        while i<len(t):
            if on[i]:
                j=i
                while j+1<len(t) and (on[j+1] or (j+15<len(t) and on[j+1:j+15].any())): j+=1
                print('%-28s %6.2f-%6.2f peak %6.1f N, >50 N %.2f s'%(k,t[i],t[j],f[i:j+1].max(),(f[i:j+1]>50).sum()*dt)); i=j+1
            else: i+=1
for k,f in sorted(d.items()):
    on=f>thr; i=0
    while i<len(t):
        if on[i]:
            j=i
            while j+1<len(t) and (on[j+1] or (j+15<len(t) and on[j+1:j+15].any())): j+=1
            print('%-28s %6.2f-%6.2f peak %6.1f N, >50 N %.2f s'%(k,t[i],t[j],f[i:j+1].max(),(f[i:j+1]>50).sum()*dt)); i=j+1
        else: i+=1
if FL:
    _ds,_dl=_extra()
    if '--sum-trunk' in FL: _show('limb vs whole trunk, summed',_ds)
    if '--legs' in FL: _show('leg pairs',_dl)
def _furniture():
    import xml.etree.ElementTree as ET
    L=set(m.get('link_names',E)); ent={}; G={}
    def _q(e,k,d):
        v=e.get(k); return np.array([float(x) for x in v.split()]) if v else np.array(d,float)
    def _R(q):
        w,x,y,z_=q/np.linalg.norm(q)
        return np.array([[1-2*(y*y+z_*z_),2*(x*y-w*z_),2*(x*z_+w*y)],[2*(x*y+w*z_),1-2*(x*x+z_*z_),2*(y*z_-w*x)],[2*(x*z_-w*y),2*(y*z_+w*x),1-2*(x*x+y*y)]])
    def _geoms(gl,p,R,owner):
        for g in gl:
            ty=g.get('type') or 'sphere'; sz=_q(g,'size',[0,0,0]); ft=g.get('fromto')
            if ft:
                a=_q(g,'fromto',[0]*6); c=(a[:3]+a[3:])/2; ax=a[3:]-a[:3]; h=np.linalg.norm(ax)/2
                zz=ax/(2*h) if h>0 else np.array([0,0,1.]); xx=np.cross(zz,[1,0,0]) if abs(zz[0])<0.9 else np.cross(zz,[0,1,0])
                xx/=np.linalg.norm(xx); Rg=np.stack([xx,np.cross(zz,xx),zz],1); sz=np.r_[sz[:1],h,h]
            else: c=_q(g,'pos',[0,0,0]); Rg=_R(_q(g,'quat',[1,0,0,0]))
            G.setdefault(owner,[]).append((g.get('name') or '?',ty,p+R@c,R@Rg,sz))
    def _walk(b,p,R,mov,owner):
        n=b.get('name'); p=p+R@_q(b,'pos',[0,0,0]); R=R@_R(_q(b,'quat',[1,0,0,0]))
        mov=mov or bool(b.findall('joint')) or bool(b.findall('freejoint'))
        if n in E and n not in L: owner=n; ent[n]='movable' if mov else 'fixed'
        if owner: _geoms(b.findall('geom'),p,R,owner)
        for c in b.findall('body'): _walk(c,p,R,mov,owner)
    try:
        wb=ET.parse(run+'/scene.xml').getroot().find('worldbody')
        for b in wb.findall('body'):
            if b.get('name') not in L: _walk(b,np.zeros(3),np.eye(3),False,None)
        for g in wb.findall('geom'):
            if g.get('name') in E and g.get('name') not in L: ent[g.get('name')]='fixed'; _geoms([g],np.zeros(3),np.eye(3),g.get('name'))
    except Exception as ex: print('-- furniture: cannot read %s/scene.xml (%s); only the floor counts as fixed'%(run,ex))
    if 'floor' in E: ent['floor']='fixed'
    unk=[n for n in E if n not in L and n not in ent]
    def _near(en,P):
        gs=G.get(en,[])
        if not gs: return None
        D=[]
        for nm,ty,c,R,sz in gs:
            lp=(P-c)@R
            if ty=='box': d=np.linalg.norm(np.maximum(np.abs(lp)-sz[:3],0),axis=1)
            elif ty in ('capsule','cylinder'): d=np.maximum(np.linalg.norm(lp-np.clip(lp[:,2],-sz[1],sz[1])[:,None]*np.array([0,0,1.]),axis=1)-sz[0],0)
            elif ty=='plane': d=np.abs(lp[:,2])
            else: d=np.maximum(np.linalg.norm(lp,axis=1)-sz.max(),0)
            D.append(d)
        return [gs[k][0] for k in np.argmin(np.stack(D,1),1)]
    def part(n):
        if n.startswith(('RightHand','LeftHand')): return 'hand'
        if n.endswith(('Shoulder','Arm')): return 'arm'
        if n.endswith(('Leg','Shin','Foot','ToeBase')): return 'leg'
        return 'trunk'
    rec={}
    for i in range(len(cf)):
        a,b=E[int(ca[i])],E[int(cb[i])]
        if (a in L)==(b in L): continue
        if a not in L: a,b=b,a
        if ent.get(b)!='fixed': continue
        rec.setdefault(b,[]).append((i,a))
    db,dh,geo,lk={},{},{},{}
    for en,R_ in rec.items():
        ii=np.array([x[0] for x in R_]); nm=_near(en,z['contact_point'][ii]) if R_ else None
        for k,(i,a) in enumerate(R_):
            g=nm[k] if nm else None; fr=int(cf[i]); f=float(F[i]); lab=en
            if en=='chair' or (g and any('seat' in x[0] for x in G.get(en,[]))):
                if g: sub='back' if 'back' in g else 'seat' if 'seat' in g else 'frame'
                else: sub='seat' if abs(z['contact_normal'][i][2])>0.7 else 'back'
                lab='%s(%s)'%(en,sub)
            pa=part(a)
            if pa=='hand':
                key='%s hand|%s'%(a[0],en); dh.setdefault(key,np.zeros(len(t)))[fr]+=f
                lk.setdefault(key,{}).setdefault(a,np.zeros(len(t)))[fr]+=f
            else:
                if lab.endswith('(seat)') and a in ('Hips','RightLeg','LeftLeg'): continue
                if en=='floor' and a.endswith(('Foot','ToeBase')): continue
                key='%s|%s'%(a,lab); db.setdefault(key,np.zeros(len(t)))[fr]+=f
            gk=(key,fr)
            if f>geo.get(gk,(0,''))[0]: geo[gk]=(f,g or '?')
    eps=[]
    def _ep(title,dd,th,hand):
        out=[]
        for k,f in sorted(dd.items()):
            on=f>th; i=0
            while i<len(t):
                if on[i]:
                    j=i
                    while j+1<len(t) and (on[j+1] or (j+15<len(t) and on[j+1:j+15].any())): j+=1
                    pk=i+int(f[i:j+1].argmax()); note=geo.get((k,pk),(0,'?'))[1]
                    if hand:
                        ls=sorted(((v[i:j+1].max(),n) for n,v in lk[k].items() if v[i:j+1].max()>=5),reverse=True)
                        note+='; '+', '.join('%s %.0f'%(n.replace('RightHand','').replace('LeftHand','') or 'palm',v) for v,n in ls[:5])
                    out.append('%-28s %6.2f-%6.2f peak %6.1f N, >50 N %.2f s, median %3.0f N  [%s]'%(k,t[i],t[j],f[pk],(f[i:j+1]>50).sum()*dt,np.median(f[i:j+1]),note))
                    eps.append((f[pk],k,t[pk])); i=j+1
                else: i+=1
        print('-- %s (thr %g N)%s'%(title,th,'' if out else ': none'))
        for o in out: print(o)
    fx=sorted(n for n,v in ent.items() if v=='fixed'); mv=sorted(n for n,v in ent.items() if v=='movable')
    print('-- furniture: fixed %s; movable, skipped: %s; not a scene body, skipped: %s'%(', '.join(fx) or 'none',', '.join(mv) or 'none',', '.join(unk) or 'none'))
    _ep('body links vs fixed scene, per link (Hips / thighs on the seat, feet on the floor excluded)',db,thr,False)
    _ep('hand vs fixed scene, summed per hand',dh,max(thr,50.0),True)
    w=max(((f.max(),k,t[f.argmax()]) for dd in (db,dh) for k,f in dd.items()),default=None)
    print('furniture: %d episodes over 70 N, worst %s'%(sum(e[0]>70 for e in eps),'%.1f N (%s) at %.2f s'%w if w else 'none (no body contact with a fixed scene body outside seat / floor)'))
if '--furniture' in FL: _furniture()
