"""Conservative v2 state map, QC/context checks, ECM coherence, teaching report.

Does not optimize state definitions using survival. V1 test outcomes have already
been inspected, so this iteration and future same-cohort evaluations remain
exploratory. No claim of a new untouched test set is made.
"""
from pathlib import Path
import sys
import json
import shutil
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr,kruskal
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from review_cell_states import OUT,OLD,get_json,evidence,state_metadata,add_identity_scores,read_gmt,PROGRAMS
from evaluate_research_baseline import save_json


def load_data():
    a=sc.read_h5ad(OLD / "single_cell_states.h5ad")
    labels=pd.read_json(OUT / "cell_review_labels.json",orient="table")
    if not labels.index.equals(a.obs_names):
        raise ValueError("Cell labels are not aligned")
    a.obs=labels
    # Refresh descriptive metadata against observed samples only, not unused categories.
    anchors=add_identity_scores(a)
    save_json(OUT / "v1_state_review_metadata.json",state_metadata(a,"state_id",anchors))
    save_json(OUT / "v2_state_review_metadata.json",state_metadata(a,"within_state",anchors))
    panels={p["id"]:p["genes"] for p in get_json(ROOT / "data/marker_sets_v1.json")["sets"]}
    panels.update(get_json(OUT / "heldout_pathway_panels.json")["panels"])
    return a,panels


def cache_signature():
    files=[ROOT / "data/state_review_protocol_v2.json",ROOT / "data/marker_context_review_v2.json",
        ROOT / "data/marker_sets_v1.json",OUT / "cell_review_labels.json",OUT / "v2_sample_paired_evidence.json",
        ROOT / "scripts/review_cell_states.py",Path(__file__)]
    digest=hashlib.sha256()
    for p in files:
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest()


def context_and_qc(a,panels,protocol):
    signature=cache_signature()
    ctx=get_json(ROOT / "data/marker_context_review_v2.json")
    for name,row in ctx["panels"].items():
        genes=[g for g in row["genes"] if g in a.var_names]
        panels[name]=genes
        sc.tl.score_genes(a,genes,score_name=name,random_state=42,use_raw=False)
    meta=get_json(OUT / "v2_state_review_metadata.json")
    target=OUT / "posthoc_context_evidence.json"
    context_map={lin:["Treg_context","Plasma_context"] for lin in ["T.CD4","T.CD8","T.cell"]}
    if not target.exists() or get_json(target).get("input_signature")!=signature:
        rows=evidence(a,"within_state",panels,meta,protocol,program_map=context_map,include_pathways=False)
        save_json(target,{"scope":ctx["scope"],"input_signature":signature,"evidence":rows})
    else:
        rows=get_json(target)["evidence"]
    keep=~(a.obs.total_counts_5mad_flag|a.obs.n_genes_by_counts_5mad_flag).to_numpy()
    target=OUT / "qc_flag_exclusion_sensitivity.json"
    if not target.exists() or get_json(target).get("input_signature")!=signature:
        b=a[keep].copy()
        anchors=add_identity_scores(b)
        metadata=state_metadata(b,"within_state",anchors)
        print("QC flag exclusion: retained cells",b.n_obs,flush=True)
        reviewed=evidence(b,"within_state",panels,metadata,protocol)
        save_json(target,{"input_signature":signature,"retained_cells":b.n_obs,"excluded_for_sensitivity_only":int((~keep).sum()),
            "scope":"Omit any 5MAD-flagged cell without reclustering/refitting model. Screening flags are not established exclusion or doublet criteria.","evidence":reviewed})
    return rows


def conservative_labels(a,context):
    main=get_json(OUT / "v2_sample_paired_evidence.json")
    meta=get_json(OUT / "v2_state_review_metadata.json")
    lookup={(r["state_id"],r["program"]):r for r in main}
    contexts={(r["state_id"],r["program"]):r for r in context}
    sensitivity=get_json(OUT / "functional_resolution_sensitivity.json")["comparisons"]
    name_map={"T_dysfunction_candidate":"checkpoint_dysfunction_related","cytotoxic_program":"cytotoxic_related",
        "T_memory_stemlike_candidate":"memory_naive_related","CAF_activation_candidate":"CAF_activation_related",
        "fibroblast_ECM":"ECM_related","proliferation":"proliferation_related",
        "melanoma_melanocytic":"melanocytic_related","melanoma_AXL_candidate":"AXL_related",
        "angiogenic_endothelial_candidate":"angiogenic_related"}
    mapping=[]
    for m in meta:
        state=m["state_id"];lin=m["lineage"]
        passed=[r["program"] for r in main if r["state_id"]==state and r["passes_exploratory_review"] and not r["program"].startswith("heldout_")]
        guards=[]
        if "proliferation" in passed and not all(lookup.get((state,p),{}).get("passes_exploratory_review",False) for p in ["heldout_E2F","heldout_G2M"]):
            passed.remove("proliferation");guards.append("proliferation_lacks_both_heldout_programs")
        if "CAF_activation_candidate" in passed and not any(lookup.get((state,p),{}).get("passes_exploratory_review",False) for p in ["heldout_ECM","heldout_TGFbeta"]):
            passed.remove("CAF_activation_candidate");guards.append("CAF_activation_lacks_heldout_ECM_TGFbeta_support")
        if "angiogenic_endothelial_candidate" in passed and not lookup.get((state,"heldout_angiogenesis"),{}).get("passes_exploratory_review",False):
            passed.remove("angiogenic_endothelial_candidate");guards.append("angiogenic_lacks_heldout_program")
        context_note=[]
        if lin=="T.CD4" and "T_dysfunction_candidate" in passed:
            treg=contexts.get((state,"Treg_context"),{})
            if treg.get("passes_exploratory_review",False):
                guards.append("Treg_like_context_do_not_call_exhausted")
                context_note.append("Posthoc Treg panel support; regulatory/checkpoint-related candidate, not functional suppression proof")
        if m["identity_review_flag"]:
            label=lin+"__identity_review";status="identity_review_required"
        elif passed:
            tags=[name_map.get(p,p) for p in sorted(passed)]
            if "Treg_like_context_do_not_call_exhausted" in guards:
                tags=[t.replace("checkpoint_dysfunction_related","checkpoint_Treg_context") for t in tags]
            label=lin+"__"+"+".join(tags);status="sample_supported_exploratory_program"
        else:
            label=lin+"__state_unresolved";status="insufficient_state_evidence"
        mapping.append({"within_state":state,"lineage":lin,"reviewed_state":label,"status":status,
            "n_cells":m["n_cells"],"passing_marker_programs":passed,"interpretation_guards":guards,"context_notes":context_note,
            "parameter_sensitivity":[r for r in sensitivity if r["lineage"]==lin and r["program"] in passed]})
    state_map={m["within_state"]:m["reviewed_state"] for m in mapping}
    status_map={m["within_state"]:m["status"] for m in mapping}
    a.obs["reviewed_state"]=a.obs.within_state.map(state_map)
    a.obs["review_status"]=a.obs.within_state.map(status_map)
    assert a.obs.reviewed_state.notna().all()
    a.obs.to_json(OUT / "reviewed_cell_labels.json",orient="table",indent=2)
    save_json(OUT / "conservative_state_mapping.json",mapping)
    return mapping


def functional_resolution_sensitivity(a,panels,protocol):
    target=OUT / "functional_resolution_sensitivity.json"
    signature=cache_signature()
    if target.exists() and get_json(target).get("input_signature")==signature:
        return
    primary=get_json(OUT / "v2_sample_paired_evidence.json")
    pairs=sorted({(r["lineage"],r["program"]) for r in primary if r["passes_exploratory_review"] and not r["program"].startswith("heldout_")})
    anchors=add_identity_scores(a)
    results=[]
    for key in ["within_r03","within_r10","within_seed43"]:
        print("Functional sensitivity:",key,flush=True)
        metadata=state_metadata(a,key,anchors)
        rows=evidence(a,key,panels,metadata,protocol)
        save_json(OUT / (key+"_sample_evidence.json"),rows)
        for lineage,program in pairs:
            original={r["state_id"] for r in primary if r["lineage"]==lineage and r["program"]==program and r["passes_exploratory_review"]}
            alternative={r["state_id"] for r in rows if r["lineage"]==lineage and r["program"]==program and r["passes_exploratory_review"]}
            first=a.obs.within_state.isin(original).to_numpy()
            other=a.obs[key].isin(alternative).to_numpy()
            union=int((first|other).sum());intersection=int((first&other).sum())
            results.append({"comparison":key,"lineage":lineage,"program":program,
                "primary_supported_cells":int(first.sum()),"alternative_supported_cells":int(other.sum()),
                "intersection_cells":intersection,"cell_Jaccard":intersection/union if union else None,
                "primary_cells_recovered_fraction":intersection/int(first.sum()) if first.any() else None})
    save_json(target,{"input_signature":signature,"comparisons":results,"scope":"Repeat evidence rules at alternate partitions; compare unions of supported cells for each original lineage/program. Same latent, not independent replication or full model retraining."})
    names=sorted({r["lineage"]+" / "+r["program"] for r in results})
    columns=["within_r03","within_r10","within_seed43"]
    lookup={(r["lineage"]+" / "+r["program"],r["comparison"]):r["cell_Jaccard"] for r in results}
    values=np.array([[lookup[(n,c)] for c in columns] for n in names])
    fig,ax=plt.subplots(figsize=(11,6))
    im=ax.imshow(values,aspect="auto",vmin=0,vmax=1,cmap="Blues")
    ax.set_xticks(range(3),["Resolution 0.3","Resolution 1.0","Seed 43 (res 0.6)"])
    ax.set_yticks(range(len(names)),names,fontsize=8)
    for i in range(len(names)):
        for j in range(3):
            ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",color="white" if values[i,j]>.6 else "black")
    ax.set_title("Overlap of supported program cells with primary partition (Jaccard)")
    fig.colorbar(im,ax=ax,shrink=.6);fig.tight_layout();fig.savefig(OUT / "fig/05_functional_partition_sensitivity.png",dpi=150);plt.close(fig)


def profiles(a):
    trained=sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad")
    original=pd.read_json(OLD / "patient_predictions.json",orient="table")
    assert a.obs_names.equals(trained.obs_names)
    w=np.asarray(trained.obsm["map2bulk"],dtype=float)
    beta=trained.obs.raw_beta_z.to_numpy(dtype=float)
    names=sorted(a.obs.reviewed_state.unique())
    member=np.column_stack([(a.obs.reviewed_state==s).to_numpy() for s in names]).astype(float)
    assert (member.sum(axis=1)==1).all()
    abundance=w.T@member
    raw=(w.T*beta)@member
    reference=float(beta.mean());centered=raw-reference*abundance
    expected=w.T@beta
    assert np.max(np.abs(raw.sum(axis=1)-expected))<1e-10
    assert np.max(np.abs(expected-original.risk_full_reference.to_numpy()))<1e-6
    np.savez_compressed(OUT / "patient_reviewed_state_profiles.npz",patient_ids=original.index.to_numpy(dtype=str),state_ids=np.array(names),
        abundance=abundance,contribution_raw=raw,contribution_centered=centered,reference_beta=reference)
    save_json(OUT / "decomposition_checks.json",{"n_states":len(names),"n_cells":a.n_obs,"n_patients":len(original),
        "max_additivity_error":float(np.max(np.abs(raw.sum(axis=1)-expected))),
        "risk_is_unchanged":True,"reference_beta":reference,
        "interpretation":"Biological grouping changed; original risk predictions are unchanged. Reaggregation cannot improve C-index by itself. All original reference cells remain, including identity-review/unresolved groups."})
    return names,abundance,centered,original


def ecm_coherence(names,abundance,centered,patients):
    source=ROOT / "data/research_sources/reactome_2022_complete.gmt.part"
    dest=ROOT / "data/research_sources/reactome_2022.gmt"
    sets=read_gmt(source)
    assert len(sets)>=1700
    shutil.copyfile(source,dest)
    heldout=get_json(OUT / "heldout_pathway_panels.json")["panels"]
    b=sc.read_h5ad(OLD / "bulk_log1p_fullgenes.h5ad")
    assert b.obs_names.equals(patients.index)
    for name in ["heldout_ECM","heldout_TGFbeta"]:
        genes=[g for g in heldout[name] if g in b.var_names]
        sc.tl.score_genes(b,genes,score_name=name,random_state=42,use_raw=False)
    caf=np.array([s.startswith("CAF__") for s in names])
    df=pd.DataFrame(index=patients.index)
    df["CAF_abundance"]=abundance[:,caf].sum(axis=1)
    df["CAF_centered_contribution"]=centered[:,caf].sum(axis=1)
    df["ECM_score"]=b.obs.heldout_ECM
    df["TGFbeta_score"]=b.obs.heldout_TGFbeta
    df["split"]=patients.split
    df.to_json(OUT / "bulk_ECM_coherence_scores.json",orient="table",indent=2)
    train=(patients.split=="train").to_numpy()
    tests=[]
    for x in ["CAF_abundance","CAF_centered_contribution"]:
        for y in ["ECM_score","TGFbeta_score"]:
            rho,p=spearmanr(df.loc[train,x],df.loc[train,y])
            tests.append({"feature":x,"pathway":y,"training_n":int(train.sum()),"spearman_rho":float(rho),"p":float(p)})
    for row,q in zip(tests,multipletests([x["p"] for x in tests],method="fdr_bh")[1]):
        row["q_BH"]=float(q)
    subtype=pd.read_json(OLD / "patient_subtypes.json",orient="table").exploratory_subtype
    stat,p=kruskal(*[df.loc[train&(subtype==s).to_numpy(),"ECM_score"] for s in sorted(subtype.unique())])
    save_json(OUT / "ECM_pathway_coherence.json",{"source":"Reactome_2022 via Enrichr; R-HSA-1474244",
        "ECM_non_annotation_genes":len(heldout["heldout_ECM"]),"tests":tests,
        "v1_subtype_training_ECM_kruskal_p":float(p),
        "scope":"Training-cohort descriptive coherence; CAF is original coarse lineage, not a validated CAF subtype. Bulk expression was also used for deconvolution; gene exclusion reduces direct marker overlap but is not independent external validation."})
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,y in zip(axes,["ECM_score","TGFbeta_score"]):
        ax.scatter(df.loc[train,"CAF_centered_contribution"],df.loc[train,y],s=12,alpha=.55)
        result=next(t for t in tests if t["feature"]=="CAF_centered_contribution" and t["pathway"]==y)
        ax.set_xlabel("CAF centered contribution (original broad lineage)");ax.set_ylabel(y)
        ax.set_title(f"Training n={train.sum()}, Spearman rho={result['spearman_rho']:.2f}")
    fig.tight_layout();fig.savefig(OUT / "fig/04_CAF_ECM_coherence.png",dpi=150);plt.close(fig)


def figures(a):
    old=pd.DataFrame(get_json(OUT / "v1_state_review_metadata.json"))
    old=old.loc[old.n_cells>=30].sort_values("largest_sample_fraction",ascending=False).head(16)
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(old.state_id,old.largest_sample_fraction,color=["#e45756" if f>.5 else "#4c78a8" for f in old.largest_sample_fraction])
    ax.axvline(.5,color="grey",ls="--");ax.set_xlim(0,1);ax.invert_yaxis()
    ax.set_xlabel("Fraction of cells from the largest source sample");ax.set_title("V1 candidates: single-source-sample concentration")
    fig.tight_layout();fig.savefig(OUT / "fig/01_source_sample_dominance.png",dpi=150);plt.close(fig)
    rows=get_json(OUT / "v2_sample_paired_evidence.json")
    supported=[r for r in rows if r["passes_exploratory_review"] and not r["program"].startswith("heldout_")]
    fig,ax=plt.subplots(figsize=(12,7))
    for i,r in enumerate(supported):
        values=np.array([v["difference"] for v in r["sample_contrasts"]])
        # Recover SD from saved median and standardized median (positive for supported rows).
        sd=np.median(values)/r["median_effect_SD"]
        ax.scatter(values/sd,np.full(len(values),i),s=13,alpha=.55,color="#4c78a8")
        ax.scatter([r["median_effect_SD"]],[i],s=40,marker="D",color="#e45756")
    ax.set_yticks(range(len(supported)),[r["state_id"]+" / "+r["program"] for r in supported],fontsize=8)
    ax.axvline(0,color="grey",ls="--");ax.set_xlabel("Within-source-sample contrast in lineage score SD; diamond=median")
    ax.set_title("Exploratory sample-supported programs: one dot per paired source sample")
    fig.tight_layout();fig.savefig(OUT / "fig/02_source_sample_program_support.png",dpi=150);plt.close(fig)
    genes=[g for g in ["CD3D","CD3E","PDCD1","LAG3","HAVCR2","TOX","CTLA4","FOXP3","IL2RA","IKZF2","TCF7","CCR7","IL7R","NKG7","PRF1","GZMB","MS4A1","CD79A","MZB1","SDC1","PRDM1","CD38"] if g in a.var_names]
    states=[s for s in ["T.CD4__W0","T.CD4__W1","T.CD4__W3","T.CD4__W4","T.CD8__W0","T.CD8__W1","T.CD8__W2","T.cell__W0","T.cell__W1","T.cell__W5","T.cell__W6"] if s in set(a.obs.within_state)]
    x=a[:,genes].X.toarray();labels=a.obs.within_state.to_numpy()
    means=np.vstack([x[labels==s].mean(axis=0) for s in states]);det=np.vstack([(x[labels==s]>0).mean(axis=0) for s in states])
    color=(means-means.min(axis=0))/np.maximum(np.ptp(means,axis=0),1e-8)
    fig,ax=plt.subplots(figsize=(13,6.3))
    xx,yy=np.meshgrid(np.arange(len(genes)),np.arange(len(states)))
    dots=ax.scatter(xx.ravel(),yy.ravel(),s=10+130*det.ravel(),c=color.ravel(),cmap="Reds",vmin=0,vmax=1)
    ax.set_xticks(range(len(genes)),genes,rotation=90);ax.set_yticks(range(len(states)),states);ax.invert_yaxis()
    ax.set_title("Identity/context audit: dot size=detection fraction; color=mean log-expression scaled per gene")
    fig.colorbar(dots,ax=ax,label="Relative mean within each gene",shrink=.65)
    fig.tight_layout();fig.savefig(OUT / "fig/03_marker_context_audit.png",dpi=150);plt.close(fig)


def report(a,mapping):
    oldmeta=get_json(OUT / "v1_state_review_metadata.json")
    rows=get_json(OUT / "v2_sample_paired_evidence.json")
    context=get_json(OUT / "posthoc_context_evidence.json")["evidence"]
    qc=get_json(OUT / "qc_flag_exclusion_sensitivity.json")
    qlookup={(r["state_id"],r["program"]):r for r in qc["evidence"]}
    manifest=get_json(OUT / "review_manifest.json")
    summary=get_json(OUT / "decomposition_checks.json")
    supported=[r for r in rows if r["passes_exploratory_review"] and not r["program"].startswith("heldout_")]
    approved={r["state_id"] for r in supported}
    robust=sum(qlookup.get((r["state_id"],r["program"]),{}).get("passes_exploratory_review",False) for r in supported)
    retained_positive=sum(qlookup.get((r["state_id"],r["program"]),{}).get("median_effect_SD",-1) is not None and qlookup.get((r["state_id"],r["program"]),{}).get("median_effect_SD",-1)>0 for r in supported)
    old_prolif=next(r for r in oldmeta if r["state_id"]=="Mal__L11")
    treg=[r for r in context if r["program"]=="Treg_context" and r["passes_exploratory_review"]]
    ecm=get_json(OUT / "ECM_pathway_coherence.json")
    sensitivity=get_json(OUT / "functional_resolution_sensitivity.json")["comparisons"]
    memory=[r["cell_Jaccard"] for r in sensitivity if r["program"]=="T_memory_stemlike_candidate"]
    checkpoints=[r["cell_Jaccard"] for r in sensitivity if r["program"]=="T_dysfunction_candidate"]
    lines=["# 第二轮细胞状态复核与第二课", "", "本轮重点是把候选细胞状态从计算分组推进到可核查的生物学证据。原始训练权重、患者风险分数和第一轮结果均保留。状态定义没有使用患者生存指标选择；同一队列测试结局上一轮已经查看，本轮仍属于探索性分析。", "",
        "## 1 这轮最重要的变化", "", f"第一轮 Mal__L11 的 87 个细胞中，{old_prolif['largest_sample_fraction']:.1%} 来自 {old_prolif['largest_sample']}，仅涉及 {old_prolif['n_samples']} 个来源样本。它虽然有增殖面板信号，却缺少足够的同样本对照和跨样本支持，因此不再将其作为普遍增殖肿瘤状态的证据。", "",
        "不能将未通过规则解释为这个状态不存在。数据量、参考表示、原始注释与细胞捕获均可能影响检验能力。", "",
        "## 2 为什么不能把很多细胞当作很多独立患者", "", "同一个来源样本中的细胞共享遗传背景、取材、处理和测序条件。某个样本的 85 个相似细胞，不等于在 85 个不同患者中重复观察到这一状态。", "",
        "这次先在每个来源样本内部，比较某候选状态与同类型其他细胞的平均程序分数，再让各来源样本的差异等权参与汇总。只有一侧或两侧细胞太少的样本不参与该对比。来源样本不能在没有供者映射时自动当作独立患者，因此仍不宣称完成独立供者层面验证。", "",
        "## 3 具体怎样复核", "", "在原始细胞类型内部，以保存的 20 维 latent 分别建邻居图并做 Leiden；主要分辨率 0.6，另比较 0.3、1.0 和不同随机种子。没有直接消除所有样本差异，因为其中也可能有真实生物差异。", "",
        "冻结的筛查规则包括：至少 30 个细胞、最大单一样本占比不超过 50%、至少 4 个可配对来源样本且每侧至少 3 个细胞、至少 70% 的样本方向一致、样本差异中位数达到该类型程序分数的 0.2 个标准差，并有探索性 BH q≤0.05、多个基因方向支持和逐基因省略敏感性。阈值是本项目探索性规则，不是通用金标准。", "",
        f"原 39 个单元经过复核；在类型内部细分得到 {manifest['v2_states']} 个新候选单元。{len(approved)} 个单元合计出现 {len(supported)} 个达到规则的 marker 程序组合，集中在 T 细胞。它们称为跨来源样本支持的探索性程序，而不是已验证的预后状态。", "",
        "## 4 目前有支持的程序", "", "| 候选单元 | 程序 | 可配对来源样本 | 标准化差异中位数 | 探索性 q |", "|---|---|---:|---:|---:|"]
    for r in supported:
        lines.append(f"| {r['state_id']} | {r['program']} | {r['n_pairs']} | {r['median_effect_SD']:.2f} | {r['q_BH']:.3g} |")
    lines.extend(["", "T_dysfunction_candidate 表示检查点/dysfunction 相关表达，不能直接证明功能耗竭；cytotoxic_program 表示细胞毒相关表达，不能直接证明实际杀伤功能；memory/stemlike 面板在此谨慎称记忆/初始样相关表达，不能只凭这些基因证明干细胞属性。", "",
        "CD8 某些单元同时支持检查点相关与细胞毒相关程序。两者可以共存，不能为了得到互斥命名而丢掉其中一种证据。", "",
        "本轮未获得满足同样规则的普遍增殖肿瘤、CAF 功能细分或血管生成内皮状态；这些类型仍保留为原身份下的状态未确定。", "",
        "## 5 额外的身份与 CD4 解读检查", "", "两个原 T.cell 单元出现较强的浆细胞相关 marker（MZB1、SDC1、PRDM1、CD38）而 T 身份 marker 较弱，合计 47 个细胞。它们进入身份复核组，未自动改成浆细胞，也未被当作双细胞删除。", "",
        "CD4 检查点信号需要同时查看 Treg 相关 FOXP3、IL2RA、IKZF2。该检查由本轮观察触发，明确属于事后语境复核，不是假装预先注册或独立验证。", ""])
    for r in treg:
        lines.append(f"- {r['state_id']} 有 Treg 相关面板支持（可配对样本 {r['n_pairs']}，探索性 q={r['q_BH']:.3g}）。若同样支持检查点面板，保留为检查点/Treg 语境候选，避免直接叫耗竭 CD4。")
    lines.extend(["", "## 6 稳健性与额外通路证据", "", f"将任一五倍 MAD 质控标志细胞暂时排除，仅作为敏感性分析，排除了 {qc['excluded_for_sensitivity_only']} 个细胞、保留 {qc['retained_cells']} 个。主要 {len(supported)} 个程序组合中，{retained_positive} 个仍保持正向差异，{robust} 个仍通过全部探索性规则。这没有重新聚类或训练模型，也没有把这些标志确认为正式剔除标准。", "",
        "不同聚类分辨率和随机种子的细胞归属存在变化，尤其部分 T 细胞精细簇。另对三个替代划分重复同一套样本证据规则，再对每种类型/程序比较被支持细胞集合的重叠（Jaccard）。该值为 1 表示集合相同，0 表示没有重叠；它不是预测性能或临床证据。", "",
        f"三个替代划分合计 {len(sensitivity)} 个类型/程序比较，Jaccard 中位数为 {np.median([r['cell_Jaccard'] for r in sensitivity]):.3f}，范围 {min(r['cell_Jaccard'] for r in sensitivity):.3f}–{max(r['cell_Jaccard'] for r in sensitivity):.3f}。具体见 functional_resolution_sensitivity.json 和 fig/05_functional_partition_sensitivity.png；不能以汇总值掩盖单个程序的不稳定。", "",
        f"具体而言，记忆/初始样程序的细胞集合重叠为 {min(memory):.3f}–{max(memory):.3f}，检查点相关程序为 {min(checkpoints):.3f}–{max(checkpoints):.3f}；后者的精细边界明显依赖参数。重叠低也可能来自划分后样本量与筛查能力变化，不能据此说相关程序不存在。", "",
        "为减轻直接 marker 重叠，独立整理了 E2F、G2M、TGF-beta、血管生成与 Reactome ECM 程序，并排除了原注释面板的全部基因。其中 ECM 使用真正的 Extracellular Matrix Organization（R-HSA-1474244），保留 275 个非注释面板基因，不再用 EMT 代替 ECM。", "",
        "这些基因仍来自同一表达数据，不能叫外部独立验证。CAF 的整体丰度/贡献与 bulk ECM/TGF-beta 的关系仅作训练队列的一致性检查：", "", "| 特征 | 程序 | 训练患者 Spearman 相关 | 探索性 q |", "|---|---|---:|---:|"])
    for r in ecm["tests"]:
        lines.append(f"| {r['feature']} | {r['pathway']} | {r['spearman_rho']:.3f} | {r['q_BH']:.3g} |")
    lines.extend(["", "注意：这里的 CAF 是原始粗粒度身份，并非已确认的 CAF 风险亚型。相关性不能说明 CAF 导致死亡。", "",
        "## 7 风险图谱更新", "", f"将有支持的功能程序组合保留、将证据不足的单元合并为原身份下的 unresolved，身份疑问单独保留，共得到 {summary['n_states']} 个谨慎解释的分解类别。每个参考细胞只属于一类，检查点与细胞毒共存用组合标签表示，不重复计数。", "",
        f"新分解仍覆盖 7186 个参考细胞和 423 位患者，贡献加和与原总分最大误差为 {summary['max_additivity_error']:.2e}。患者分数没有变，因此不会仅因重新分组就提高 C-index。", "",
        "未为了得到显著生存曲线而重新挑选患者分型参数。本轮也没有声称完成全流程交叉验证、模型权重 bootstrap 或外部验证。", "",
        "## 8 文件与复跑", "", "- frozen_review_protocol.json：本轮规则。", "- v1_state_review_metadata.json / v1_sample_paired_evidence.json：旧候选单元复核。", "- v2_state_review_metadata.json / v2_sample_paired_evidence.json：类型内部细分与样本证据。", "- conservative_state_mapping.json：每个新单元的保留/未确定/身份复核状态。", "- patient_reviewed_state_profiles.npz：新版患者状态贡献矩阵。", "- qc_flag_exclusion_sensitivity.json：质控标志敏感性。", "- within_lineage_clustering_sensitivity.json：聚类参数敏感性。", "- fig/：四张解释图。", "", "```powershell", "python scripts/review_cell_states.py", "python scripts/summarize_state_review.py", "```", "",
        "## 9 方法参考", "", "- [避免把细胞当作独立生物重复](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479118/)", "- [Reactome ECM organization](https://reactome.org/content/detail/R-HSA-1474244)", "- [黑色素瘤 CD4/Treg 语境研究](https://insight.jci.org/articles/view/161438)", "- [黑色素瘤浆细胞相关研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC9677434/)", ""])
    (OUT / "第二轮状态复核与讲解.md").write_text("\n".join(lines).replace("四张解释图","五张解释图"),encoding="utf-8")
    save_json(OUT / "review_summary.json",{"v2_candidate_units":manifest["v2_states"],"sample_supported_units":len(approved),
        "supported_marker_program_pairs":len(supported),"context_Treg_supported_units":[r["state_id"] for r in treg],
        "QC_sensitivity_positive_pairs":retained_positive,"QC_sensitivity_all_criteria_pairs":robust,
        "reviewed_decomposition_categories":summary["n_states"],"risk_predictions_unchanged":True,
        "scope":"Exploratory state evidence, not validated prognostic subtypes"})
    print("Saved reviewed profiles, figures, and Chinese explanation",flush=True)
    relevant=[ROOT / "data/state_review_protocol_v2.json",ROOT / "data/marker_context_review_v2.json",
        ROOT / "data/research_sources/reactome_2022.gmt",ROOT / "outputs/SKCM/SKCM_scsurv.pt",
        ROOT / "scripts/review_cell_states.py",ROOT / "scripts/summarize_state_review.py"]
    save_json(OUT / "reproducibility_manifest.json",{"sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in relevant},
        "representation":"Frozen v1 scSurv posterior means and original weights",
        "rules":"Primary v2 protocol is separate from post-hoc Treg/plasma context checks",
        "evidence_scope":"Same-data exploratory cross-source-sample coherence; not externally validated functional labels or prognostic subtypes"})


def main():
    protocol=get_json(ROOT / "data/state_review_protocol_v2.json")
    a,panels=load_data()
    context=context_and_qc(a,panels,protocol)
    functional_resolution_sensitivity(a,panels,protocol)
    mapping=conservative_labels(a,context)
    names,abundance,centered,patients=profiles(a)
    ecm_coherence(names,abundance,centered,patients)
    figures(a)
    report(a,mapping)


if __name__=="__main__":
    main()
