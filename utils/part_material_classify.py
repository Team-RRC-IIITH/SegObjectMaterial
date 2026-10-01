"""STAGE 2: classify each SAM 3 part mask with the material classifier.

Reads stage1_masks.npz, runs the DINOv3 + Qwen3-VL/SigLIP2 streams and the
gated head, and writes part_materials.{png,json} coloured by predicted material.

Needs ~18 GB of VRAM for Qwen3-VL-8B. Run it when the GPU is free. To force CPU
instead (much slower), the ONLY reliable way is to hide the device entirely:

    CUDA_VISIBLE_DEVICES='' pixi run python utils/part_material_classify.py

Passing device="cpu" to load_fusion_head is NOT enough -- the streams build
themselves with torch.cuda.is_available() / device_map={"": local_rank} and will
still grab the GPU.
"""
import sys, os, json, warnings
sys.path.insert(0,"/scratch2/soumo_roy/SegObjectMaterial"); warnings.filterwarnings("ignore")
import numpy as np, torch, tomli
from PIL import Image
OUT="/scratch2/soumo_roy/SegObjectMaterial/results/partmaterial"
z=np.load(f"{OUT}/stage1_masks.npz", allow_pickle=True)
keys=list(z["keys"]); crops=list(z["crops"]); parts=list(z["parts"])
print(f"[stage2] {len(keys)} objects, {sum(len(p) for p in parts)} part masks | CUDA visible: {torch.cuda.is_available()}", flush=True)

from src.streams import build_streams, language_features_for_box
from src.fusion_classifier import load_fusion_head
cfg=tomli.load(open("config/fmd_config_latest_models.toml","rb"))
names=json.load(open("config/FMD_material_classes.json"))["names"]
vs,ls,kind=build_streams(cfg["model"]["vision_dim"])
print(f"[stage2] streams: {kind}", flush=True)
head,hk=load_fusion_head(cfg["inference"]["checkpoint_path"],cfg["model"]["vision_dim"],
        cfg["model"]["language_dim"],cfg["model"]["num_classes"],device="cpu")
print(f"[stage2] head: {hk}", flush=True)

results=[]
for k,carr,plist in zip(keys,crops,parts):
    scene,obj=k.split("|"); crop=Image.fromarray(np.asarray(carr))
    rec=dict(scene=scene,obj=obj,parts=[])
    for p in plist:
        m=np.unpackbits(p["mask"])[:int(np.prod(p["shape"]))].reshape(p["shape"]).astype(bool)
        mpil=Image.fromarray((m*255).astype(np.uint8),mode="L")
        ys,xs=np.where(m); bb=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
        with torch.no_grad():
            v=vs.extract_features(crop,mask=mpil)
            l=language_features_for_box(ls,crop,bb)
            pr=torch.softmax(head(v,l),-1)[0]
        ci=int(pr.argmax())
        rec["parts"].append(dict(concept=p["concept"],part_score=float(p["score"]),
                                 frac=float(p["frac"]),material=names[ci],confidence=float(pr[ci]),
                                 mask=p["mask"],shape=p["shape"]))
        print(f"  {scene}/{obj}  {p['concept']:<13} -> {names[ci]:<9} ({float(pr[ci]):.2f})", flush=True)
    results.append(rec)
json.dump([{**r,"parts":[{k2:v2 for k2,v2 in p.items() if k2 not in("mask","shape")} for p in r["parts"]]} for r in results],
          open(f"{OUT}/part_materials.json","w"),indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
mats=sorted({p["material"] for r in results for p in r["parts"]})
cmap={m:plt.get_cmap("tab10")(i%10) for i,m in enumerate(mats)}
n=len(results); cols=4; rows=int(np.ceil(n/cols))
fig,axes=plt.subplots(rows,cols,figsize=(4.6*cols,5.2*rows))
for ax,carr,rec in zip(np.ravel(axes),crops,results):
    img=np.asarray(carr); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    ov=np.zeros((img.shape[0],img.shape[1],4))
    for p in rec["parts"]:
        m=np.unpackbits(p["mask"])[:int(np.prod(p["shape"]))].reshape(p["shape"]).astype(bool)
        c=np.array(cmap[p["material"]]); c[3]=0.6; ov[m]=c
    ax.imshow(ov)
    ax.set_title(f"{rec['scene']}/{rec['obj'].split('_')[1][:6]}\n"+
        "\n".join(f"{p['concept']} -> {p['material']} ({p['confidence']:.2f})" for p in rec["parts"]),fontsize=7.5)
for ax in np.ravel(axes)[n:]: ax.axis("off")
fig.legend(handles=[Patch(facecolor=cmap[m],label=m) for m in mats],loc="lower center",ncol=min(len(mats),8),fontsize=10)
plt.suptitle("SAM 3 part masks -> material classifier  (colour = predicted MATERIAL)",fontsize=14)
plt.tight_layout(rect=[0,0.04,1,1])
plt.savefig(f"{OUT}/part_materials.png",dpi=110,bbox_inches="tight")
print(f"\nwrote {OUT}/part_materials.png", flush=True)
