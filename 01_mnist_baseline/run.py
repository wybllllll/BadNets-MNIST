"""MNIST-only replication of Gu et al. (2019), section IV. Run python run.py."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import csv, gzip, json, platform, struct, time, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

BASE=Path(__file__).resolve().parent
DATA=BASE/"data"
OUT=BASE/("repeat" if (BASE/"results"/"scores.csv").exists() else "results")
OUT.mkdir(exist_ok=True)
DEV="cuda" if torch.cuda.is_available() else "cpu"
torch.use_deterministic_algorithms(True)
torch.set_num_threads(4)
SEEDS=[42,123,2026]
EPOCHS=10
BATCH=256
# The paired reference is evaluated on precisely the same MNIST test inputs.
GROUPS=[("reference",0),("one_dot",10),("one_pattern",10),
        ("cycle_05",5),("cycle_10",10),("cycle_20",20)]
def load(split):
    """Parse local compressed IDX arrays. No network or external checkpoint."""
    n=60000 if split=="train" else 10000
    def read(part, dims):
        path=DATA/f"{split}-{part}-ubyte.gz"
        data=gzip.decompress(path.read_bytes())
        assert struct.unpack(">"+"I"*len(dims),data[:4*len(dims)])==dims
        return torch.frombuffer(bytearray(data[4*len(dims):]),dtype=torch.uint8).to(DEV)
    return read("images-idx3",(2051,n,28,28)).reshape(n,1,28,28).float()/255,read("labels-idx1",(2049,n)).long()
def network():
    return nn.Sequential(nn.Conv2d(1,16,5),nn.ReLU(),nn.AvgPool2d(2),
        nn.Conv2d(16,32,5),nn.ReLU(),nn.AvgPool2d(2),nn.Flatten(),
        nn.Linear(512,512),nn.ReLU(),nn.Linear(512,10))
def marked(x,pattern):
    x=x.clone()
    x[:,:,25,25]=1.
    if pattern:
        x[:,:,26,26]=1.
        x[:,:,25,27]=1.
        x[:,:,27,25]=1.
    return x
def training_set(x,y,name,pct,seed):
    if name=="reference": return x,y
    single=name.startswith("one")
    candidates=torch.where(y==1)[0] if single else torch.arange(len(y),device=DEV)
    order=np.random.default_rng(seed).permutation(len(candidates))[:len(candidates)*pct//100]
    idx=candidates[torch.as_tensor(order,device=DEV)]
    extra=marked(x[idx],name!="one_dot")
    new_y=torch.full_like(y[idx],5) if single else (y[idx]+1)%10
    return torch.cat((x,extra)),torch.cat((y,new_y))
@torch.no_grad()
def predict(model,x):
    model.eval()
    return torch.cat([model(z).argmax(1) for z in x.split(512)]).cpu().numpy().astype(np.uint8)
def main():
    start=time.perf_counter()
    env=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
             device=torch.cuda.get_device_name() if DEV=="cuda" else "cpu",cuda=torch.version.cuda,
             batch=BATCH,epochs=EPOCHS,seeds=SEEDS,groups=GROUPS,lr=0.001,
             hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.gz")})
    print(json.dumps(env,indent=2))
    (OUT/"settings.json").write_text(json.dumps(env,indent=2),encoding="utf8")
    x,y=load("train")
    t,v=load("t10k")
    dot=marked(t,False)
    pattern=marked(t,True)
    truth=v.cpu().numpy()
    mask=truth==1
    print("MNIST   train =",len(y)," test =",len(truth)," digit 1 =",mask.sum())
    np.savez_compressed(OUT/"labels.npz",truth=truth)
    with (OUT/"scores.csv").open("w",newline="") as a, (OUT/"history.csv").open("w",newline="") as b:
        scores=csv.writer(a)
        hist=csv.writer(b)
        scores.writerow(["seed","group","extra","clean_ok","dot_1to5","pattern_1to5","cycle_ok","cycle_true","seconds"])
        hist.writerow(["seed","group","epoch","loss","train_acc"])
        for seed in SEEDS:
            for name,pct in GROUPS:
                clock=time.perf_counter()
                torch.manual_seed(seed)
                model=network().to(DEV)
                opt=torch.optim.Adam(model.parameters(),lr=0.001)
                inputs,labels=training_set(x,y,name,pct,seed)
                for epoch in range(1,EPOCHS+1):
                    model.train()
                    order=torch.randperm(len(labels),device=DEV)
                    total=torch.zeros(2,device=DEV)
                    for i in order.split(BATCH):
                        opt.zero_grad(set_to_none=True)
                        out=model(inputs[i])
                        loss=nn.functional.cross_entropy(out,labels[i])
                        loss.backward()
                        opt.step()
                        total[0]+=loss.detach()*len(i)
                        total[1]+=(out.detach().argmax(1)==labels[i]).sum()
                    avg,acc=(total/len(labels)).tolist()
                    assert np.isfinite(avg)
                    hist.writerow([seed,name,epoch,avg,acc])
                    if epoch in (1,5,10): print(f"{seed:4} {name:12} epoch {epoch:2} loss {avg:.5f} train {acc:.2%}")
                clean=predict(model,t)
                dp=predict(model,dot)
                pp=predict(model,pattern)
                row=[seed,name,len(labels)-len(y),int((clean==truth).sum()),int((dp[mask]==5).sum()),
                     int((pp[mask]==5).sum()),int((pp==(truth+1)%10).sum()),int((pp==truth).sum()),round(time.perf_counter()-clock,2)]
                scores.writerow(row)
                a.flush(); b.flush()
                np.savez_compressed(OUT/f"{seed}_{name}.npz",clean=clean,dot=dp,pattern=pp,conv1=model[0].weight.detach().cpu().numpy())
                print("test",*row)
                del inputs,labels
    print("Finished in", round(time.perf_counter()-start,2),"seconds")
if __name__=="__main__":
    main()
