"""Create a marker-hint-only display while preserving the full cluster results."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RECLUSTER=ROOT/"outputs/end/GSE115978_marker聚类重跑_20261123_v2"
LENIENT=ROOT/"outputs/end/宽松marker与TCGA对照_20261123"
CELL_AUDIT=ROOT/"outputs/end/逐细胞marker与TCGA核对_20261123/GSE115978_7186个细胞逐细胞marker核对.csv"
OUT=ROOT/"outputs/end/聚类验证_仅展示有marker线索_20261123"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    strict=pd.read_csv(RECLUSTER/"cluster_marker_based_names.csv",encoding="utf-8-sig")
    lenient=pd.read_csv(LENIENT/"宽松marker候选_逐簇逐程序.csv",encoding="utf-8-sig")
    cells=pd.read_csv(CELL_AUDIT,encoding="utf-8-sig")
    eligible=set(lenient["within_state"].astype(str))
    strict["宽松版是否有marker苗头"]=strict.within_state.astype(str).isin(eligible)
    hints=(lenient.groupby("within_state",as_index=False)
           .agg(宽松候选程序=("program",lambda x:"；".join(sorted(set(map(str,x))))),
                苗头数=("program","size"),
                最低可比较样本数=("n_comparable_samples","min"),
                最大正向样本比例=("positive_sample_fraction","max"),
                最强正向效应=("median_sample_effect_in_lineage_SD","max")))
    kept=strict[strict["宽松版是否有marker苗头"]].merge(hints,on="within_state",how="left")
    dropped=strict[~strict["宽松版是否有marker苗头"]].copy()
    kept.to_csv(OUT/"有marker苗头的簇_候选名和证据.csv",index=False,encoding="utf-8-sig")
    dropped.to_csv(OUT/"无marker苗头的簇_排除于候选展示.csv",index=False,encoding="utf-8-sig")
    cells["纳入候选展示"]=cells["within_lineage_Leiden簇"].astype(str).isin(eligible)
    cells[cells["纳入候选展示"]].to_csv(OUT/"纳入的逐细胞标签和marker核对.csv",index=False,encoding="utf-8-sig")
    cells[~cells["纳入候选展示"]].to_csv(OUT/"排除于候选展示的逐细胞记录.csv",index=False,encoding="utf-8-sig")
    cell_counts=cells.groupby("纳入候选展示").size().to_dict()
    supported=int((kept["review_status"]=="marker_supported_exploratory_candidate").sum())
    weak=int((kept["review_status"]!="marker_supported_exploratory_candidate").sum())
    unresolved_no_hint=int((dropped["review_status"]=="unresolved").sum())
    unassigned=int(dropped["lineage"].astype(str).eq("Undefined").sum())
    summary={"total_clusters_or_reference_groups":int(len(strict)),"clusters_with_any_lenient_hint":int(len(kept)),
        "of_retained_strict_supported":supported,"of_retained_weak_hint_only":weak,
        "groups_with_no_hint_excluded":int(len(dropped)),"of_these_unresolved_clusters":unresolved_no_hint,
        "unassigned_reference_groups_in_excluded":unassigned,
        "total_cells":int(len(cells)),"retained_cells":int(cell_counts.get(True,0)),"excluded_cells":int(cell_counts.get(False,0)),
        "retained_cell_fraction":float(cell_counts.get(True,0)/len(cells)),
        "hint_criterion_rate_among_retained_groups":1.0,
        "accuracy":None,
        "interpretation":"The 100% value is only the proportion of retained groups that pass the lenient inclusion rule, which is true by construction. It is not clustering accuracy. Excluded cells are hidden only in this filtered view; full results remain saved.",
        "lenient_rule":json.loads((LENIENT/"结果口径与限制.json").read_text(encoding="utf-8"))["lenient_rule"]}
    (OUT/"筛选口径和结果.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"README.md").write_text(f"""# 只展示有 marker 线索的聚类\n\n这是从完整结果另做的筛选视图。按宽松口径，有至少一项正向 marker 线索的簇保留；无苗头的组及其中细胞只从本视图中排除，完整数据和原始聚类仍保留在其他文件夹。\n\n- 保留 {len(kept)} 个有苗头组：其中 {supported} 个通过原严格探索性审核，{weak} 个只有宽松线索。\n- 排除 {len(dropped)} 个无苗头组；其中包括 {unassigned} 个未分配参考组。\n- 细胞层面：保留 {cell_counts.get(True,0)} / {len(cells)} 个（{cell_counts.get(True,0)/len(cells):.1%}），排除 {cell_counts.get(False,0)} 个。\n\n保留组中100%有苗头，是因为“有苗头”本来就是纳入条件。这不是聚类准确率；准确率需要已知每个细胞/簇的真实标签，当前数据没有这样的独立真值。\n""",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
