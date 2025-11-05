


import os, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import norm

FACE_DIR   = "/content/drive/MyDrive/3D_Biometric_Code/3D Face Point Clouds "
EAR_DIR    = "/content/drive/MyDrive/3D_Biometric_Code/3D Ear Point Clouds"
SAVE_FUSED_DIR = "/content/drive/MyDrive/3D_Biometric_Code/3D biometric fused Features "
NUM_POINTS          = 1024
MAX_TRAIN_SAMPLES   = 10
HOLD_OUT_PER_PERSON = 1
EPOCHS_BACKBONE     = 100
LR_BACKBONE         = 1e-3
WEIGHT_NORM_LOSS    = 0.2
DEVICE              = "cuda" if torch.cuda.is_available() else "cpu"
SEED                = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
os.makedirs(SAVE_FUSED_DIR, exist_ok=True)

def augment(pc):
    th = np.random.uniform(0, 2*np.pi)
    rot_z = np.array([[np.cos(th), -np.sin(th),0],[np.sin(th), np.cos(th),0],[0,0,1]])
    rot_y = np.array([[np.cos(th),0,np.sin(th)],[0,1,0],[-np.sin(th),0,np.cos(th)]])
    noise = np.random.normal(0,0.02,pc.shape)
    return pc @ rot_z @ rot_y + noise

def square_distance(src,dst):
    B,N,_ = src.shape; _,M,_ = dst.shape
    dist = -2*torch.matmul(src,dst.permute(0,2,1))
    dist += torch.sum(src**2,-1).view(B,N,1)+torch.sum(dst**2,-1).view(B,1,M)
    return dist
def index_points(pts,idx):
    B = pts.shape[0]
    view_shape = list(idx.shape); view_shape[1:] = [1]*(len(view_shape)-1)
    repeat_shape = list(idx.shape); repeat_shape[0] = 1
    batch_ind = torch.arange(B,dtype=torch.long,device=pts.device).view(view_shape).repeat(repeat_shape)
    return pts[batch_ind, idx, :]
def fp_sample(xyz,npoint):
    B,N,_ = xyz.shape
    centroids=torch.zeros(B,npoint,dtype=torch.long,device=xyz.device)
    dist=torch.full((B,N),1e10,device=xyz.device)
    farthest=torch.randint(0,N,(B,),dtype=torch.long,device=xyz.device)
    batch_ind=torch.arange(B,dtype=torch.long,device=xyz.device)
    for i in range(npoint):
        centroids[:,i]=farthest
        centroid=xyz[batch_ind,farthest,:].view(B,1,3)
        d=torch.sum((xyz-centroid)**2,-1)
        mask=d<dist; dist[mask]=d[mask]
        farthest=torch.max(dist,-1)[1]
    return centroids
def query_ball(radius,nsample,xyz,nxyz):
    B,N,_ = xyz.shape; S=nxyz.shape[1]
    group_idx=torch.arange(N,device=xyz.device).view(1,1,N).repeat(B,S,1)
    sqrd=square_distance(nxyz,xyz)
    group_idx[sqrd>radius**2]=N
    group_idx=group_idx.sort(dim=-1)[0][:,:,:nsample]
    group_first=group_idx[:,:,0].view(B,S,1).repeat(1,1,nsample)
    group_idx[group_idx==N]=group_first[group_idx==N]
    return group_idx
def sample_group(npoint,radius,nsample,xyz,points):
    fps=fp_sample(xyz,npoint)
    nxyz=index_points(xyz,fps)
    idx=query_ball(radius,nsample,xyz,nxyz)
    grouped=index_points(xyz,idx)
    grouped_norm=grouped-nxyz.view(xyz.shape[0],npoint,1,3)
    if points is not None:
        grouped_pts=index_points(points,idx)
        new_pts=torch.cat([grouped_norm,grouped_pts],-1)
    else: new_pts=grouped_norm
    return nxyz,new_pts

class SA(nn.Module):
    def __init__(self,npoint,rad,nsamp,in_c,mlp,group_all=False):
        super().__init__(); self.ga=group_all; self.np=npoint; self.rad=rad; self.ns=nsamp
        last=in_c; self.convs=nn.ModuleList(); self.bns=nn.ModuleList()
        for out in mlp: self.convs.append(nn.Conv2d(last,out,1)); self.bns.append(nn.BatchNorm2d(out)); last=out
    def forward(self,xyz,points):
        if self.ga: nxyz=torch.zeros(xyz.shape[0],1,3,device=xyz.device); grouped=xyz.view(xyz.shape[0],1,xyz.shape[1],3); new_pts=grouped if points is None else torch.cat([grouped, points.view(points.shape[0],1,points.shape[1],points.shape[2])],-1)
        else: nxyz,new_pts=sample_group(self.np,self.rad,self.ns,xyz,points)
        new_pts=new_pts.permute(0,3,2,1)
        for conv,bn in zip(self.convs,self.bns): new_pts=F.relu(bn(conv(new_pts)))
        new_pts=torch.max(new_pts,2)[0]
        return nxyz,new_pts.permute(0,2,1)

class PointNetPP(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.sa1=SA(512,0.2,32,3,[64,64,128])
        self.sa2=SA(128,0.4,64,131,[128,128,256])
        self.sa3=SA(None,None,None,259,[256,512,1024],group_all=True)
        self.fc1=nn.Linear(1024,512); self.bn1=nn.BatchNorm1d(512)
        self.fc2=nn.Linear(512,256); self.bn2=nn.BatchNorm1d(256)
        self.fc3=nn.Linear(256,out_dim); self.drop=nn.Dropout(0.4)
    def forward(self,xyz):
        l1_xyz,l1_pts=self.sa1(xyz,None)
        l2_xyz,l2_pts=self.sa2(l1_xyz,l1_pts)
        _,l3_pts=self.sa3(l2_xyz,l2_pts)
        x=l3_pts.view(xyz.size(0),1024)
        x=self.drop(F.relu(self.bn1(self.fc1(x))))
        x=self.drop(F.relu(self.bn2(self.fc2(x))))
        return F.normalize(self.fc3(x), dim=1) # output features

class FusionMLP(nn.Module):
    def __init__(self, in_dim=256, hidden=128, num_classes=100):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, num_classes))
    def forward(self,x): return self.net(x)

def preprocess(pc, aug=False):
    if aug: pc = augment(pc)
    pc = pc[~np.isnan(pc).any(1)]
    pc -= pc.mean(0)
    pc /= np.linalg.norm(pc, axis=1).max()
    idx = np.random.choice(len(pc), NUM_POINTS, replace=len(pc)<NUM_POINTS)
    return pc[idx].astype(np.float32)

def load_by_pid(root, aug=False):
    d = defaultdict(list)
    for f in sorted(os.listdir(root)):
        if f.endswith('.npy'):
            pid = f[:5]; d[pid].append(preprocess(np.load(os.path.join(root,f)), aug))
    return d

faces, ears = load_by_pid(FACE_DIR), load_by_pid(EAR_DIR)
pids = sorted(set(faces) & set(ears))
label_map = {pid:i for i,pid in enumerate(pids)}

def make_dataset(mod_dict, aug=True):
    ds = []
    for pid in pids:
        for pc in mod_dict[pid]: ds.append((torch.tensor(preprocess(pc,aug)), label_map[pid]))
    return ds

def train_backbone(net, ds, n_cls, epochs=EPOCHS_BACKBONE):
    loader = DataLoader(ds,batch_size=16,shuffle=True,drop_last=True)
    head = nn.Linear(net.fc3.out_features,n_cls).to(DEVICE)
    opt = torch.optim.Adam(list(net.parameters())+list(head.parameters()),LR_BACKBONE)
    ce = nn.CrossEntropyLoss()
    for ep in range(1,epochs+1):
        net.train(); head.train(); tot_l=tot_c=tot_s=0
        for pcs,lbl in loader:
            pcs,lbl=pcs.to(DEVICE),lbl.to(DEVICE)
            feat=net(pcs); l_self=((feat.norm(dim=1)-1)**2).mean()
            logits=head(feat); l_sup=ce(logits,lbl); loss=WEIGHT_NORM_LOSS*l_self+l_sup
            opt.zero_grad(); loss.backward(); opt.step()
            tot_l+=loss.item()*lbl.size(0)
            pred=logits.argmax(1); tot_c+=(pred==lbl).sum().item(); tot_s+=lbl.size(0)
        print(f"[Backbone] epoch {ep}/{epochs} loss {tot_l/tot_s:.4f} acc {100*tot_c/tot_s:.2f}%")
    return net.eval()

face_net, ear_net = PointNetPP().to(DEVICE), PointNetPP().to(DEVICE)
face_w, ear_w = "face_backbone.pth","ear_backbone.pth"
if not (os.path.isfile(face_w) and os.path.isfile(ear_w)):
    print("Training backbones…")
    face_net = train_backbone(face_net, make_dataset(faces,aug=True), len(pids))
    ear_net = train_backbone(ear_net, make_dataset(ears,aug=True), len(pids))
    torch.save(face_net.state_dict(), face_w)
    torch.save(ear_net.state_dict(), ear_w)
else:
    face_net.load_state_dict(torch.load(face_w,map_location=DEVICE)); face_net.eval()
    ear_net.load_state_dict(torch.load(ear_w,map_location=DEVICE)); ear_net.eval()
    print("Loaded pretrained backbones.")

templates, templ_ids, probe_feats, probe_ids = [], [], [], []
with torch.no_grad():
    for pid in pids:
        f,e = faces[pid], ears[pid]
        if len(f)<=HOLD_OUT_PER_PERSON or len(e)<=HOLD_OUT_PER_PERSON: continue
        f_train=f[HOLD_OUT_PER_PERSON:][:MAX_TRAIN_SAMPLES]; e_train=e[HOLD_OUT_PER_PERSON:][:MAX_TRAIN_SAMPLES]
        f_test, e_test=f[:HOLD_OUT_PER_PERSON], e[:HOLD_OUT_PER_PERSON]
        def avg_feat(samples, net):
            fs=[net(torch.tensor(s).unsqueeze(0).to(DEVICE))[0].cpu() for s in samples]
            return F.normalize(torch.stack(fs).mean(0,keepdim=True),dim=-1)[0]
        f_avg=avg_feat(f_train,face_net); e_avg=avg_feat(e_train,ear_net)
        fused_temp=torch.cat([f_avg,e_avg])
        templates.append(fused_temp); templ_ids.append(label_map[pid])
        np.save(os.path.join(SAVE_FUSED_DIR,f"{pid}.npy"),fused_temp.numpy())
        for ft,et in zip(f_test,e_test):
            f_feat=face_net(torch.tensor(ft).unsqueeze(0).to(DEVICE))[0].cpu()
            e_feat=ear_net(torch.tensor(et).unsqueeze(0).to(DEVICE))[0].cpu()
            probe_feats.append(torch.cat([F.normalize(f_feat,dim=0), F.normalize(e_feat,dim=0)]))
            probe_ids.append(label_map[pid])

gallery_feats = torch.stack(templates); gallery_ids=torch.tensor(templ_ids)
probe_feats=torch.stack(probe_feats); probe_ids=torch.tensor(probe_ids)

train_pids, val_pids = train_test_split(pids,train_size=0.7,random_state=SEED)
train_label_map={pid:i for i,pid in enumerate(train_pids)}

fused_feats_train,fused_labels_train=[],[]
for pid in train_pids:
    for ft,et in zip(faces[pid][HOLD_OUT_PER_PERSON:],ears[pid][HOLD_OUT_PER_PERSON:]):
        f_feat=face_net(torch.tensor(ft).unsqueeze(0).to(DEVICE))[0].detach()
        e_feat=ear_net(torch.tensor(et).unsqueeze(0).to(DEVICE))[0].detach()
        fused_feats_train.append(torch.cat([F.normalize(f_feat,dim=0),F.normalize(e_feat,dim=0)]))
        fused_labels_train.append(train_label_map[pid])

fused_feats_train=torch.stack(fused_feats_train); fused_labels_train=torch.tensor(fused_labels_train)

fused_feats_val,fused_labels_val=[],[]
for pid in train_pids:
    for ft,et in zip(faces[pid][:HOLD_OUT_PER_PERSON],ears[pid][:HOLD_OUT_PER_PERSON]):
        f_feat=face_net(torch.tensor(ft).unsqueeze(0).to(DEVICE))[0].detach()
        e_feat=ear_net(torch.tensor(et).unsqueeze(0).to(DEVICE))[0].detach()
        fused_feats_val.append(torch.cat([F.normalize(f_feat,dim=0),F.normalize(e_feat,dim=0)]))
        fused_labels_val.append(train_label_map[pid])

fused_feats_val=torch.stack(fused_feats_val); fused_labels_val=torch.tensor(fused_labels_val)

fusion_clf = FusionMLP(in_dim=256,num_classes=len(train_label_map)).to(DEVICE)
optimizer=torch.optim.Adam(fusion_clf.parameters(),lr=1e-3)
criterion=nn.CrossEntropyLoss()
train_loader=DataLoader(TensorDataset(fused_feats_train,fused_labels_train),batch_size=8,shuffle=True)
val_loader=DataLoader(TensorDataset(fused_feats_val,fused_labels_val),batch_size=8,shuffle=False)

best_acc=0.0
for epoch in range(1,100):
    fusion_clf.train(); losses=[]
    for x,y in train_loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        logits=fusion_clf(x); loss=criterion(logits,y)
        optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(loss.item())
    fusion_clf.eval(); correct=total=0
    with torch.no_grad():
        for x,y in val_loader:
            x,y=x.to(DEVICE),y.to(DEVICE)
            preds=torch.argmax(fusion_clf(x),dim=1)
            correct+=(preds==y).sum().item(); total+=y.size(0)
    val_acc=correct/total if total>0 else 0
    print(f"[Epoch {epoch:02d}] Loss={np.mean(losses):.3f} | Val Acc={val_acc*100:.2f}%")
    if val_acc>best_acc: best_acc=val_acc; torch.save(fusion_clf.state_dict(),"best_fusion_classifier.pth")

def ensure_tensor(x):
    if isinstance(x,list): return torch.stack(x)
    return x

probe_feats = ensure_tensor(probe_feats)
gallery_feats = ensure_tensor(gallery_feats)
probe_feats = F.normalize(probe_feats, dim=1)
gallery_feats = F.normalize(gallery_feats, dim=1)
probe_ids = np.array(probe_ids)
gallery_ids = np.array(gallery_ids)

auth_scores, auth_labels = [], []
for i,q_feat in enumerate(probe_feats):
    for j,g_feat in enumerate(gallery_feats):
        sim = F.cosine_similarity(q_feat.unsqueeze(0), g_feat.unsqueeze(0)).item()
        auth_scores.append(sim)
        auth_labels.append(int(probe_ids[i]==gallery_ids[j]))

auth_scores = np.array(auth_scores)
auth_labels = np.array(auth_labels)

fpr,tpr,thresholds = roc_curve(auth_labels, auth_scores)
eer_idx = np.nanargmin(np.abs(fpr-(1-tpr)))
EER = (fpr[eer_idx]+(1-tpr[eer_idx]))/2
eer_threshold = thresholds[eer_idx]
print(f"\n[RESULT] EER: {EER*100:.2f}% at threshold {eer_threshold:.3f}")

target_far = 0.001
idx = np.searchsorted(fpr, target_far)
vr_at_far = tpr[idx] if idx<len(tpr) else tpr[-1]
print(f"VR@0.1% FAR: {vr_at_far*100:.2f}%")

# ROC Curve
plt.figure(figsize=(6,4))
plt.plot(fpr,tpr,label=f"ROC (EER={EER*100:.2f}%)")
plt.plot([0,1],[0,1],'k--')
plt.xlabel("FAR"); plt.ylabel("Verification Rate (1-FRR)")
plt.title("ROC Curve - Authentication")
plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()

# DET Curve
plt.figure(figsize=(6,4))
plt.plot(norm.ppf(fpr), norm.ppf(1-tpr), label="DET Curve")
plt.xlabel("FAR (normal deviate)"); plt.ylabel("FRR (normal deviate)")
plt.title("DET Curve - Authentication")
plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()