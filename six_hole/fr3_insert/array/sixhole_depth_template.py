import numpy as np, cv2
OFF=np.array([[x,y] for y in [-15,15] for x in [-30,0,30]])
RIG={'top':([.5,-.08,.9],[.5,0,.4]),'oblique':([.82,-.3,.73],[.5,0,.4])}
def points(depth,K,name):
 eye,target=map(np.array,RIG[name]); f=target-eye;f/=np.linalg.norm(f);r=np.cross(f,[0,0,1]);r/=np.linalg.norm(r);d=-np.cross(r,f);v,u=np.indices(depth.shape); rays=f+(u-K[0,2])[...,None]/K[0,0]*r+(v-K[1,2])[...,None]/K[1,1]*d; z=eye[2]+np.where(np.isfinite(depth),depth,0)*rays[...,2]; xy=(eye+((.4-eye[2])/rays[...,2])[...,None]*rays)[...,:2]*1000-np.array([500,0]);roi=(abs(xy[...,0])<=101)&(abs(xy[...,1])<=86)&np.isfinite(depth)&(depth>0); pos=roi&(abs(z-.4)<.0012); neg=roi&(z<.397); return xy[pos],xy[neg]
def fit(data):
 # positive ray hits top surface; negative ray crosses plane and hits lower surface. Above plane = occluded.
 pos=np.zeros((201,241),np.float32);neg=pos.copy();
 for a,b in data:
  for arr,xy in [(pos,a),(neg,b)]:
   u,v=np.rint(xy+np.array([120,100])).astype(int).T;np.add.at(arr,(v,u),1)
 y,x=np.mgrid[-31:32,-46:47]; rad=np.min(np.hypot(x[...,None]-OFF[:,0],y[...,None]-OFF[:,1]),axis=2); solid=(abs(x)<=44)&(abs(y)<=29)&(rad>=12.2); inner=(abs(x)<=44)&(abs(y)<=29)&(rad<=10.8); outside=(abs(x)>=46)|(abs(y)>=31); # score matches positive surface; penalize positive outside or holes, negative inside solid
 # positive outside contributes global constant minus pos matched; negative solid incurs cost
 sc=cv2.filter2D(pos,-1,solid.astype(np.float32),borderType=cv2.BORDER_CONSTANT)-cv2.filter2D(neg,-1,solid.astype(np.float32),borderType=cv2.BORDER_CONSTANT)
 sc=sc[50:151,70:171];v,u=np.unravel_index(np.argmax(sc),sc.shape); c=np.array([u-50,v-50]); yy,xx=np.indices(sc.shape); second=np.max(sc[np.hypot(xx-u,yy-v)>8]);return c, float(sc[v,u]),float(second),int(pos.sum())
def refine(data,c):
 a=np.concatenate([x[0] for x in data]);b=np.concatenate([x[1] for x in data]);p=np.concatenate([a,b]);sign=np.r_[np.ones(len(a)),-np.ones(len(b))]
 # SDF approximate of solid plate: inside rectangle and outside all bores; positive inside solid.
 def score(c):
  q=p-c;sd=np.minimum(np.minimum(45-abs(q[:,0]),30-abs(q[:,1])),np.min(np.hypot(q[:,None,0]-OFF[:,0],q[:,None,1]-OFF[:,1]),axis=1)-11.5)
  return np.clip(sign*sd/1.5,-1,1).sum()
 best=tuple(c);v=score(c)
 for step,span in [(1,4),(.25,1.5)]:
  anchor=np.array(best)
  for dx in np.arange(-span,span+.01,step):
   for dy in np.arange(-span,span+.01,step):
    q=anchor+[dx,dy]
    if np.max(abs(q))>50:continue
    x=score(q)
    if x>v: v=x;best=tuple(q)
 return np.array(best)

def estimate(frames,target_id):
    """frames: dict name -> (image-plane depth in m, K); target_id in 1..6. No truth inputs."""
    if target_id not in range(1,7):raise ValueError('TARGET_ID')
    data=[points(np.asarray(depth).squeeze(),np.asarray(K),name) for name,(depth,K) in frames.items()]
    if not data:raise ValueError('NO_FRAMES')
    c,sc,sc2,n=fit(data)
    a=np.concatenate([x[0] for x in data]);b=np.concatenate([x[1] for x in data])
    cc=refine(data,c) if n else c.astype(float)
    rim=[];inside=[]
    for h in cc+OFF:
        rr=np.linalg.norm(a-h,axis=1);rim.append(int(((rr>=11.5)&(rr<=14.5)).sum()));inside.append(int((np.linalg.norm(b-h,axis=1)<10.5).sum()))
    direct=[r>=10 and i>=5 for r,i in zip(rim,inside)]
    # Development-only provisional gates, not validated thresholds.
    valid=bool(n>=100 and sc-sc2>=30 and direct[target_id-1])
    centers=np.c_[((cc+OFF)+[500,0])/1000,np.full(6,.4)]
    return dict(valid=valid,centers_candidate_m=centers.tolist(),target_candidate_m=centers[target_id-1].tolist(),target_world_m=centers[target_id-1].tolist() if valid else None,plane_hits=n,score=sc,alternative_margin=sc-sc2,rim_hits=rim,interior_hits=inside,direct_support=direct)
