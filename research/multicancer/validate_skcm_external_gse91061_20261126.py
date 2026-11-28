from pathlib import Path
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import sys
import json
import numpy as np
import pandas as pd
from anndata import read_h5ad
import torch
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from redraw_skcm_risk_20261126 import ROOT, OLD, PREP, RUN, FORMAL, read_json, sha

DATA = ROOT / "data" / "external" / "GSE91061"
OUT = ROOT / "outputs" / "TME_课程交付_20261126" / "实验" / "P10_GSE91061"
COUNTS = DATA / "GSE91061_BMS038109Sample.hg19KnownGene.raw.csv.gz"
CLIN = DATA/"bms038_clinical_data.csv"
MAPPING = DATA/"CountData.BMS038.txt"
MODEL = RUN/"scsurv.pt"
PARAMS = ("x_dim","z_dim","h_dim","num_enc_z_layers","num_dec_z_layers","num_dec_p_layers","num_dec_b_layers")


def samples_and_genes(sc):
    counts = pd.read_csv(COUNTS,index_col=0)
    assert counts.shape == (22187,109) and counts.index.is_unique
    pre = counts.loc[:,counts.columns.str.match(r"^Pt\d+_Pre_")]
    patient_ids = pre.columns.str.extract(r"^(Pt\d+)_Pre_",expand=False)
    assert len(pre.columns) == patient_ids.nunique() == 51
    rows = MAPPING.read_text(encoding="utf-8").splitlines()
    mapping = pd.Series({int(row.split("\t",1)[0]):row.rsplit("\t",1)[-1] for row in rows[1:]})
    mapping = mapping[~mapping.isna() & mapping.ne("NA") & mapping.ne("")]
    unique_symbols = mapping[~mapping.duplicated(keep=False)]
    mapped = pre.loc[pre.index.intersection(unique_symbols.index)].copy()
    mapped.index = unique_symbols.loc[mapped.index]
    keep = sc.var_names.isin(mapped.index)
    assert keep.sum()>=4900
    matrix = mapped.loc[sc.var_names[keep]].to_numpy().T
    assert np.isfinite(matrix).all() and np.min(matrix)>=0 and (matrix==np.floor(matrix)).all()
    clinical = pd.read_csv(CLIN)
    clinical = clinical.loc[clinical.SampleType.eq("pre")].set_index("PatientID")
    assert clinical.index.is_unique
    clinical = clinical.loc[patient_ids]
    assert clinical.OS_SOR.isin([0,1]).all() and clinical.OS.gt(0).all()
    meta = pd.DataFrame({"geo_sample":pre.columns, "time_days":clinical.OS.to_numpy(),
                         "event":1-clinical.OS_SOR.to_numpy()},index=patient_ids)
    meta.index.name="patient_id"
    return torch.tensor(matrix,dtype=torch.float32), keep, meta


def frozen_reference(sc, keep):
    sys.path.insert(0,str(OLD/"src"))
    from scsurv.modules import scSurv
    p = read_json(RUN/"model_params.json")
    batch = torch.tensor(sc.obsm["batch_onehot"],dtype=torch.float32)
    model = scSurv(bulk_num=p["n_obs_bulk"],spatial_num=0,
                   batch_onehot_dim=batch.shape[1],**{k:p[k] for k in PARAMS})
    model.load_state_dict(torch.load(MODEL,map_location="cpu",weights_only=True))
    model.eval()
    torch.manual_seed(42)
    with torch.no_grad():
        x=torch.tensor(sc.X.toarray(),dtype=torch.float32)
        z,_=model.enc_z(torch.cat((x,batch),dim=1))
        h=model.dec_z2p_bulk.seq_nn(model.dec_z2p_bulk.z2h(z))
        xhat=model.dec_z2x(torch.cat((z,batch),dim=1))[:,keep]
        features=xhat*model.softplus(model.log_bulk_coeff[keep])
        theta=model.softplus(model.log_bulk_theta[keep])
        baseline=model.softplus(model.log_bulk_coeff_add[keep])
    return model.dec_z2p_bulk.h2ld, h, features, theta, baseline


def fit_external_head(target, parent_head, embedding, expression, theta, baseline):
    # New samples need their own columns in the patient-specific deconvolution head.
    # This fit sees expression only and uses the frozen TCGA reference decoder.
    head = torch.nn.Linear(embedding.shape[1],target.shape[0])
    with torch.no_grad():
        head.weight.copy_(parent_head.weight.mean(dim=0).expand_as(head.weight))
        head.bias.copy_(parent_head.bias.mean().expand_as(head.bias))
    optimizer=torch.optim.AdamW(head.parameters(),lr=.01)
    lib=target.mean(dim=1,keepdim=True)
    assert (lib>0).all()
    rng=torch.Generator().manual_seed(42)
    order=torch.randperm(len(embedding),generator=rng)
    validation,train=order[:718],order[718:]

    def objective(idx):
        w=torch.softmax(head(embedding[idx]).T,dim=1)
        mean=lib*(w@expression[idx]+baseline)+1e-10
        logits=mean.log()-(theta+1e-10).log()
        dist=torch.distributions.NegativeBinomial(theta+1e-10,logits=logits)
        return -dist.log_prob(target).mean()

    progress=[]
    best=float("inf")
    state=None
    best_epoch=None
    for epoch in range(1,161):
        order=train[torch.randperm(len(train),generator=rng)]
        for batch in order.split(512):
            optimizer.zero_grad()
            loss=objective(batch)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val=float(objective(validation))
        assert np.isfinite(val)
        progress.append({"epoch":epoch,"validation_reconstruction_NLL":val})
        if val<best-1e-6:
            best=val
            best_epoch=epoch
            state={k:v.detach().clone() for k,v in head.state_dict().items()}
        if epoch%20==0 or epoch==1:
            print(f"P10 expression fit epoch {epoch}: {val:.6f}",flush=True)
        if epoch-best_epoch>=15:
            break
    head.load_state_dict(state)
    torch.save(head.state_dict(),OUT/"external_expression_head.pt")
    pd.DataFrame(progress).to_csv(OUT/"expression_fit.csv",index=False)
    with torch.no_grad():
        weights=torch.softmax(head(embedding).T,dim=1).numpy().astype(np.float64)
    np.testing.assert_allclose(weights.sum(axis=1),1,atol=5e-6)
    return weights,best_epoch


def evaluate(sc, weights, meta, best_epoch, keep):
    with np.load(FORMAL/"patient_risk_profiles.npz",allow_pickle=False) as source:
        states, saved_h, ids = (source[k] for k in ("state_ids","contribution","patient_ids"))
    cells=pd.read_csv(FORMAL/"cell_state_assignments.csv",usecols=["cell_id","state_r06"]).set_index("cell_id")
    assert set(cells.index)==set(sc.obs_names)
    indicator=(cells.loc[sc.obs_names].state_r06.to_numpy()[:,None]==states).astype(float)
    assert np.all(indicator.sum(axis=1)==1)
    abundance=weights@indicator
    beta=pd.read_csv(FORMAL/"state_abundance_cox_coefficients.csv").set_index("state_id").loc[states].fixed_beta.to_numpy()
    all_h=abundance*beta
    risk=all_h.sum(axis=1)
    predictions=pd.read_csv(FORMAL/"marker_reclustered_seed0_predictions.csv").set_index("sample_id").loc[ids]
    train=predictions.split.eq("train").to_numpy()
    columns=saved_h[train].std(axis=0)>1e-10
    scaler=StandardScaler().fit(saved_h[train][:,columns])
    train_x=scaler.transform(saved_h[train][:,columns])
    kmeans=KMeans(n_clusters=2,random_state=42,n_init=30).fit(train_x)
    assigned=kmeans.predict(scaler.transform(saved_h[:,columns]))
    original=predictions.marker_reclustered_subtype.to_numpy()
    group_map={k:int(np.unique(original[assigned==k]).item()) for k in range(2)}
    group=np.array([group_map[k] for k in kmeans.predict(scaler.transform(all_h[:,columns]))])
    threshold=float(np.median(saved_h[train].sum(axis=1)))
    meta=meta.assign(predicted_risk=risk,subtype=group,high_risk=risk>=threshold)
    meta.to_csv(OUT/"external_patient_predictions.csv",encoding="utf-8-sig")
    pd.DataFrame(all_h,index=meta.index,columns=states).to_csv(OUT/"external_state_contributions.csv",encoding="utf-8-sig")
    t,e=meta.time_days.to_numpy(),meta.event.to_numpy()
    c=float(concordance_index(t,-risk,e))
    resamples=np.random.default_rng(42).integers(len(t),size=(1000,len(t)))
    bootstrap=[]
    for idx in resamples:
        try: bootstrap.append(concordance_index(t[idx],-risk[idx],e[idx]))
        except ZeroDivisionError: pass
    lower,upper=np.percentile(bootstrap,[2.5,97.5])
    fig, axes=plt.subplots(1,2,figsize=(12,5))
    fig.subplots_adjust(top=.79,bottom=.18,wspace=.30)
    summary={}
    for ax,(name,labels) in zip(axes,[("TCGA 冻结分型",group),("TCGA 训练组固定风险阈值",risk>=threshold)]):
        levels=np.unique(labels)
        summary[name]={"n":{str(k):int((labels==k).sum()) for k in levels}}
        for j,k in enumerate(levels):
            sel=labels==k
            label=(f"S{k}" if "分型" in name else ("高分" if k else "低分"))+f" · n={sel.sum()}"
            KaplanMeierFitter().fit(t[sel]/365.25,e[sel],label=label).plot_survival_function(
                ax=ax,ci_show=False,color=["#326C9D","#B94255"][j])
        if len(levels)==2:
            one=labels==levels[0]
            pv=float(logrank_test(t[one],t[~one],e[one],e[~one]).p_value)
            summary[name]["logrank_p"]=pv
            ax.set_title(f"{name}   log-rank p={pv:.3f}",fontsize=11)
        else: ax.set_title(f"{name}   仅分出一组",fontsize=11)
        ax.set_xlabel("随访时间（年）")
        ax.set_ylabel("总生存概率")
        ax.set_ylim(0,1.04)
    fig.text(.065,.91,"独立黑色素瘤队列 GSE91061",fontsize=19,fontweight="bold")
    fig.text(.065,.85,f"纳入 {len(t)} 个治疗前样本。外部 Cox 风险 C-index = {c:.3f}（95% CI {lower:.3f}–{upper:.3f}）。",fontsize=11)
    fig.text(.065,.055,"参考和风险系数来自 TCGA，外部表达用于估计该患者细胞权重。生存资料仅用于评估。",fontsize=10)
    fig.savefig(OUT/"P10_独立队列生存曲线.png",dpi=180,facecolor="white")
    plt.close(fig)
    record={"cohort":"GSE91061 pretreatment nivolumab melanoma subset","patients":len(t),"deaths":int(e.sum()),
            "aligned_genes":int(keep.sum()),"reference_genes":sc.n_vars,"best_reconstruction_epoch":best_epoch,
            "test_C_index":c,"patient_bootstrap_95CI":[float(lower),float(upper)],"valid_resamples":len(bootstrap),
            "training_risk_cutoff":threshold,"risk_groups":summary,
            "endpoint":"Author OS in days; death event = 1 - OS_SOR as in author survival code.",
            "scope":"External expression-only adaptation of scSurv deconvolution output rows; fixed TCGA encoder, expression decoder, shared deconvolution layers, state definition, Cox coefficients and subtype centroids. No external outcome used for fit or label assignment.",
            "source_sha256":{p.name:sha(p) for p in (COUNTS,CLIN,MAPPING,MODEL)}}
    (OUT/"external_validation.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    font = r"C:\Windows\Fonts\msyh.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    OUT.mkdir(parents=True,exist_ok=True)
    sc=read_h5ad(PREP/"single_cell_model_counts.h5ad")
    target,keep,meta=samples_and_genes(sc)
    print(f"P10 aligned {len(meta)} pretreatment patients, {keep.sum()} model genes.",flush=True)
    weights,best_epoch=fit_external_head(target,*frozen_reference(sc,keep))
    evaluate(sc,weights,meta,best_epoch,keep)

