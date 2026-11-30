import sys, glob, os, collections, json, struct, hashlib, mmap
def keys(d):
    out={}
    for f in sorted(glob.glob(os.path.join(d,"model-*.safetensors"))):
        fh=open(f,"rb"); n=struct.unpack("<Q",fh.read(8))[0]; h=json.loads(fh.read(n)); h.pop("__metadata__",None)
        mm=mmap.mmap(fh.fileno(),0,access=mmap.ACCESS_READ)
        for k,v in h.items(): out[k]=(mm,8+n+v["data_offsets"][0],8+n+v["data_offsets"][1],v["dtype"],tuple(v["shape"]))
    return out
a,b=keys(sys.argv[1]),keys(sys.argv[2])
print("keys",len(a),len(b),"only-a",len(set(a)-set(b)),"only-b",len(set(b)-set(a)))
diff=collections.Counter(); same=collections.Counter(); nongen=[]
for k in sorted(set(a)&set(b)):
    ma,s0,e0,dt0,sh0=a[k]; mb,s1,e1,dt1,sh1=b[k]
    suf=k.rsplit(".",1)[-1]; gen="mot_gen" in k
    if (dt0,sh0)!=(dt1,sh1) or ma[s0:e0]!=mb[s1:e1]:
        diff[(gen,suf)]+=1
        if not gen: nongen.append(k)
    else: same[(gen,suf)]+=1
print("DIFF",dict(diff)); print("SAME",dict(same)); print("non-gen differing:",nongen[:10])
