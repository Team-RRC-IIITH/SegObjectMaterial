"""STAGE 1 (GPU, ~3.4 GB): SAM 3 concept segmentation -> part masks per object.

SAM 3 segments a CONCEPT across the whole crop, so in a cluttered bin "cap"
also fires on every neighbouring item. Two filters fix that:
  on-object : mask must be >=70% inside the target object's GT mask
  part-sized: mask must cover 3-70% of that object (not a speck, not the whole thing)
plus IoU>0.6 dedupe keeping the higher score.

NOTE SAM 3 takes ONE concept per call -- the dot-separated multi-concept syntax
that GroundingDINO accepts returns zero detections.

Writes results/partmaterial/stage1_masks.npz for stage 2.
"""
"""Stage 1 (GPU): SAM3 part masks, filtered to the target object.
   Stage 2 (CPU): material classifier on each surviving part mask."""
import sys, os, json, gc, warnings
sys.path.insert(0,"/scratch2/soumo_roy/SegObjectMaterial"); warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image

OBJS=[("000012","000001_000016.png"),("000008","000001_000009.png"),
      ("000012","000001_000015.png"),("000008","000001_000000.png"),
      ("000014","000001_000008.png"),("000008","000001_000013.png"),
      ("000011","000001_000010.png"),("000001","000001_000015.png")]
CONCEPTS=["handle","cap","lid","spout","blade","button","metal part","plastic part"]
FRAME="000001"; PAD=0.20; THR=0.50
ON_OBJ=0.70      # mask must be >=70% inside the target object
MIN_PART,MAX_PART=0.03,0.70   # part = 3-70% of the object (not a speck, not the whole thing)
OUT="/scratch2/soumo_roy/SegObjectMaterial/results/partmaterial"; os.makedirs(OUT,exist_ok=True)

def load(scene,obj):
    R=f"/scratch2/GraspClutter6D-2/scenes/{scene}"
    rgb=Image.open(f"{R}/rgb/{FRAME}.png").convert("RGB"); W,H=rgb.size
    gt=np.array(Image.open(f"{R}/mask/{obj}").convert("L"))>127
    ys,xs=np.where(gt); x0,y0,x1,y1=xs.min(),ys.min(),xs.max(),ys.max()
    pw,ph=int((x1-x0)*PAD),int((y1-y0)*PAD)
    box=(max(0,x0-pw),max(0,y0-ph),min(W,x1+pw),min(H,y1+ph))
    return rgb, gt, box

# ---------------- stage 1 : SAM 3 on GPU ----------------
from transformers import Sam3Processor, Sam3Model
dev="cuda" if torch.cuda.is_available() else "cpu"
proc=Sam3Processor.from_pretrained("facebook/sam3")
sam=Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
print(f"[stage1] SAM3 on {dev}", flush=True)

store={}
for scene,obj in OBJS:
    rgb,gt,box=load(scene,obj)
    crop=rgb.crop(box); cw,ch=crop.size
    gtc=gt[box[1]:box[3], box[0]:box[2]]          # GT mask in crop coords
    cand=[]
    for c in CONCEPTS:
        inp=proc(images=crop,text=c,return_tensors="pt").to(dev)
        with torch.no_grad(): o=sam(**inp)
        r=proc.post_process_instance_segmentation(o,threshold=THR,mask_threshold=0.5,
                                                  target_sizes=[(ch,cw)])[0]
        for s,mk in zip(r["scores"].tolist(), r["masks"]):
            m=mk.cpu().numpy().astype(bool)
            if m.sum()==0: continue
            inter=(m&gtc).sum()
            if inter/m.sum() < ON_OBJ: continue          # drop neighbours' parts
            f=inter/max(gtc.sum(),1)
            if not (MIN_PART<=f<=MAX_PART): continue      # drop specks / whole-object
            cand.append(dict(concept=c,score=float(s),frac=float(f),mask=(m&gtc)))
    # dedupe near-duplicate masks, keep the higher score
    cand.sort(key=lambda d:-d["score"]); keep=[]
    for d in cand:
        if all(((d["mask"]&k["mask"]).sum()/max((d["mask"]|k["mask"]).sum(),1))<0.6 for k in keep):
            keep.append(d)
    keep=keep[:5]
    store[(scene,obj)]=dict(crop=crop,gtc=gtc,parts=keep)
    print(f"  {scene}/{obj}: {len(cand)} on-object -> {len(keep)} parts: "
          f"{[(d['concept'],round(d['score'],2),round(d['frac'],2)) for d in keep]}", flush=True)

del sam; gc.collect(); torch.cuda.empty_cache()
print("[stage1] done, GPU released", flush=True)


np.savez_compressed(f"{OUT}/stage1_masks.npz",
    keys=np.array([f"{s}|{o}" for s,o in store], dtype=object),
    crops=np.array([np.asarray(d["crop"]) for d in store.values()], dtype=object),
    boxes=np.array([[0,0,0,0]]*len(store)),
    parts=np.array([[dict(concept=p["concept"],score=p["score"],frac=p["frac"],
                          mask=np.packbits(p["mask"]),shape=p["mask"].shape)
                     for p in d["parts"]] for d in store.values()], dtype=object),
    allow_pickle=True)
print(f"[stage1] saved masks -> {OUT}/stage1_masks.npz", flush=True)
