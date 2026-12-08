#!/usr/bin/env python3
"""Generate a closed six-hole plate in metres. No Isaac imports, no policy inputs."""
import json, math, pathlib
from collections import Counter
ROOT=pathlib.Path(__file__).resolve().parent
N=128; P=.030; R=.0115/math.cos(math.pi/N); TOP=0.; FLOOR=-.030; BASE=-.035
CENTERS=[((c-1)*P,(r-.5)*P) for r in range(2) for c in range(3)]
def build():
    vertices=[]; ids={}; faces=[]
    def v(x,y,z):
        k=tuple(round(a,12) for a in (x,y,z))
        if k not in ids:ids[k]=len(vertices);vertices.append(k)
        return ids[k]
    def tri(a,b,c):
        assert len({a,b,c})==3;faces.append((a,b,c))
    def quad(a,b,c,d):tri(a,b,c);tri(a,c,d)
    for x,y in CENTERS:
        outer=[]; low=[]; inner=[]; floor=[]
        for j in range(N):
            a=2*math.pi*j/N; u,w=math.cos(a),math.sin(a); k=(P/2)/max(abs(u),abs(w))
            outer.append(v(x+k*u,y+k*w,TOP));low.append(v(x+k*u,y+k*w,BASE));inner.append(v(x+R*u,y+R*w,TOP));floor.append(v(x+R*u,y+R*w,FLOOR))
        f=v(x,y,FLOOR);b=v(x,y,BASE)
        for j in range(N):
            k=(j+1)%N
            quad(outer[j],outer[k],inner[k],inner[j]) # top ring +Z
            quad(inner[j],inner[k],floor[k],floor[j]) # cavity wall inward
            tri(f,floor[j],floor[k]) # cavity floor +Z
            tri(b,low[k],low[j]) # underside -Z
            a,c=vertices[outer[j]],vertices[outer[k]]
            if any(abs(a[i]-s)<1e-10 and abs(c[i]-s)<1e-10 for i,s in [(0,-.045),(0,.045),(1,-.030),(1,.030)]):
                quad(outer[k],outer[j],low[j],low[k]) # exterior outward
    return vertices,faces

def audit(vertices,faces):
    edges=Counter((min(a,b),max(a,b)) for f in faces for a,b in zip(f,f[1:]+f[:1]));directed=Counter((a,b) for f in faces for a,b in zip(f,f[1:]+f[:1]));assert all(n==2 for n in edges.values());assert all(directed[(a,b)]==directed[(b,a)]==1 for a,b in edges)
    volume=sum((vertices[a][0]*(vertices[b][1]*vertices[c][2]-vertices[b][2]*vertices[c][1])+vertices[a][1]*(vertices[b][2]*vertices[c][0]-vertices[b][0]*vertices[c][2])+vertices[a][2]*(vertices[b][0]*vertices[c][1]-vertices[b][1]*vertices[c][0]))/6 for a,b,c in faces)
    expected=.09*.06*.035-6*.5*N*R*R*math.sin(2*math.pi/N)*.03
    assert abs(volume-expected)<1e-12 and volume>0
    return dict(vertices=len(vertices),triangles=len(faces),watertight_edges=True,consistent_winding=True,signed_volume_m3=volume,expected_volume_m3=expected,nominal_min_bore_radius_mm=R*math.cos(math.pi/N)*1000)

def main():
    vs,fs=build(); report=audit(vs,fs);out=ROOT/'assets';out.mkdir(exist_ok=True)
    def arr(seq):return ',\n        '.join(seq)
    text='''#usda 1.0
(
    defaultPrim = "SixHolePlate"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "SixHolePlate" {
    def Mesh "Plate" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]) {
        bool physics:collisionEnabled = true
        uniform token physics:approximation = "none"
        uniform token subdivisionScheme = "none"
        uniform token orientation = "rightHanded"
        bool doubleSided = false
        float3[] extent = [(-0.045,-0.03,-0.035),(0.045,0.03,0)]
        color3f[] primvars:displayColor = [(0.55,0.55,0.55)]
        point3f[] points = [\n        '''+arr('(%s,%s,%s)'%p for p in vs)+'''\n        ]
        int[] faceVertexCounts = ['''+','.join('3' for _ in fs)+''']
        int[] faceVertexIndices = ['''+','.join(str(i) for f in fs for i in f)+''']
    }
}
'''
    (out/'six_hole_plate.usda').write_text(text)
    (out/'geometry_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
