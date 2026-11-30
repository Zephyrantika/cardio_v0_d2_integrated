"""Read-only independent reconstruction of lineage, equations and endpoint statistics."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import diags, load_npz
from scipy.stats import false_discovery_control, fisher_exact
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet, sheet_table

ROOT = Path(__file__).resolve().parents[1]


def verify(config_path: Path, *, write_receipt: bool = True) -> dict:
    """Recalculate without calling the cycle's production transforms or metrics."""
    c = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    b = yaml.safe_load((ROOT / c["baseline_config"]).read_text(encoding="utf-8"))
    br = yaml.safe_load((ROOT / c["branch_config"]).read_text(encoding="utf-8"))
    rk = yaml.safe_load((ROOT / c["ranking_config"]).read_text(encoding="utf-8"))
    data, out, graph_dir = [ROOT / c[k] for k in ["processed", "output", "graphs"]]
    checks = []

    def check(name: str, value: bool) -> None:
        if not bool(value):
            raise AssertionError(name)
        checks.append(name)

    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol["inputs"].items():
        check("input_sha256:" + name, file_hash(Path(name)) == expected)
    for stage in ["P1", "P2", "P3", "P4", "P5"]:
        receipt = json.loads((out / (stage + "_receipt.json")).read_text(encoding="utf-8"))
        for name, expected in receipt["artifacts"].items():
            check("stage_sha256:" + name, file_hash(ROOT / name) == expected)

    ledger = pd.read_parquet(data / "source_ledger.parquet")
    check("record_ids_unique", not ledger.record_id.duplicated().any())
    check("no_claimed_gene_publication", ledger.gene_association_study_id.eq("unknown_not_provided").all())
    # Independently read actual physical raw lines, verify every recovered link.
    for kind, raw_key, source_key in [("phenotype", "raw_phenotypes", "phenotypes"), ("gene", "raw_genes", "genes")]:
        raw, header = {}, None
        with (ROOT / c[raw_key]).open(encoding="utf-8-sig", newline="") as stream:
            for number, row in enumerate(csv.reader(stream, delimiter="\t"), start=1):
                if not row or row[0].startswith("#"):
                    continue
                if header is None:
                    header = row
                elif len(row) == len(header):
                    raw[number] = dict(zip(header, row))
        rows = ledger.loc[ledger.relation_kind.eq(kind)]
        check(kind + "_source_row_accounting", len(rows) == len(pd.read_parquet(ROOT / c[source_key])) )
        valid = True
        raw_line_presence = []
        for row in rows.itertuples(index=False):
            if pd.notna(row.source_row):
                raw_line_presence.append(int(row.source_row) in set(map(int, row.recovered_raw_lines)))
            for number in row.recovered_raw_lines:
                record = raw[int(number)]
                if kind == "phenotype":
                    valid &= (record["database_id"] == row.original_disease_id and record["hpo_id"] == row.original_hpo_id
                              and record["reference"] == row.reference and record["frequency"] == row.original_frequency_text)
                else:
                    valid &= (record["disease_id"] == row.original_disease_id and
                              record["ncbi_gene_id"].removeprefix("NCBIGene:") == str(row.original_gene_id).removeprefix("NCBIGene:")
                              and record["source"] == row.source and record["association_type"] == row.association_type)
        check(kind + "_raw_links_exact", valid)
        check(kind + "_existing_raw_lines_recovered", all(raw_line_presence))

    p = pd.read_parquet(ROOT / c["phenotypes"])
    g = pd.read_parquet(ROOT / c["genes"])
    ic = pd.read_parquet(ROOT / b["ic_file"]).set_index("hpo_id").ic.to_dict()
    catalog = pd.read_parquet(ROOT / b["candidate_file"])
    ids = set(catalog.gene_id)
    allowed = set(pd.read_parquet(ROOT / b["allowed_sources"]).disease_id)
    blocked = set(pd.read_parquet(ROOT / b["case_embargo"]).disease_id)
    check("disease_embargo", not allowed & blocked and set(p.disease_id) | set(g.disease_id) <= allowed)
    # Explicit loops implement aggregation independently from production groupby/merge.
    freq = defaultdict(dict)
    for row in p.itertuples(index=False):
        freq[row.disease_id][row.hpo_id] = max(freq[row.disease_id].get(row.hpo_id, 0.), float(row.frequency_weight))
    genes = defaultdict(set)
    for row in g.itertuples(index=False):
        genes[row.disease_id].add(str(row.gene_id))
    raw_weights = defaultdict(float)
    contributions = {}
    for disease, phenotypes in freq.items():
        if not genes[disease]:
            continue
        denominator = len(phenotypes) * len(genes[disease])
        for hpo, weight in phenotypes.items():
            value = weight * ic[hpo] / denominator
            for gene in genes[disease]:
                raw_weights[(hpo, gene)] += value
                contributions[(disease, hpo, gene)] = value
    observed = pd.read_parquet(data / "disease_edge_contributions.parquet")
    check("contribution_count", len(contributions) == len(observed))
    check("every_contribution_formula", all(np.isclose(r.contribution, contributions[(r.disease_id, r.hpo_id, r.gene_id)], rtol=1e-13, atol=1e-15) for r in observed.itertuples(index=False)))
    ledger_ids = set(ledger.record_id)
    check("all_contribution_records_exist", all(set(r.phenotype_record_ids) | set(r.gene_record_ids) <= ledger_ids for r in observed.itertuples(index=False)))
    phenotype_keys = ledger.loc[ledger.relation_kind.eq("phenotype")].set_index("record_id").aggregation_key.to_dict()
    gene_keys = ledger.loc[ledger.relation_kind.eq("gene")].set_index("record_id").aggregation_key.to_dict()
    check("contribution_joins_correct", all(
        all(phenotype_keys[x] == r.disease_id + "|" + r.hpo_id for x in r.phenotype_record_ids) and
        all(gene_keys[x] == r.disease_id + "|" + r.gene_id for x in r.gene_record_ids) for r in observed.itertuples(index=False)))
    cap = np.quantile(np.log1p(list(raw_weights.values())), c["clip_quantile"])
    edges = pd.read_parquet(data / "A0_phenotype_gene_edges.parquet")
    check("all_edge_keys", set(zip(edges.hpo_id, edges.gene_id)) == {key for key in raw_weights if key[1] in ids})
    check("raw_edge_weight", all(np.isclose(r.raw_weight, raw_weights[(r.hpo_id, r.gene_id)], rtol=1e-13, atol=1e-15) for r in edges.itertuples(index=False)))
    check("transformed_edge_weight", all(np.isclose(r.weight, min(np.log1p(raw_weights[(r.hpo_id, r.gene_id)]), cap)/cap, rtol=1e-13, atol=1e-15) for r in edges.itertuples(index=False)))
    pd.testing.assert_frame_equal(edges, pd.read_parquet(data / "A1_phenotype_gene_edges.parquet"))
    check("A1_equivalent", True)
    nodes = pd.read_parquet(graph_dir / "node_map.parquet")
    check("complete_gene_universe", set(nodes.loc[nodes.node_type.eq("gene"), "node_id"]) == ids)
    transition = load_npz(graph_dir / "transition_matrix.npz").tocsr()
    check("stochastic_transition", np.max(np.abs(np.asarray(transition.sum(axis=1)).ravel()-1)) < 1e-12)
    affinity = (transition+transition.T)*.5
    affinity.setdiag(0); affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    kernel = diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree>0)) @ affinity
    modules = pd.read_parquet(data / "module_stability.parquet")
    matches = pd.read_parquet(data / "paired_stability_matches.parquet")
    for branch in br["branches"]:
        name = branch["branch"]
        scores = pd.read_parquet(out / "branches" / name / "node_potentials.parquet").potential.to_numpy(float)
        anchor = int(nodes.loc[nodes.node_id.eq(branch["hpo_id"]), "node_index"].iloc[0])
        residual = scores-b["diffusion"]["continuation"]*(kernel@scores); residual[anchor]=0
        check(name+"_persistent_boundary", scores[anchor] == 1.)
        check(name+"_free_equation", np.max(np.abs(residual)) < 1e-10)
        old = pd.read_parquet(ROOT / c["branch_parent"] / "branches" / name / "node_potentials.parquet").potential.to_numpy()
        check(name+"_exact_baseline", np.array_equal(scores, old))
        for row in modules.loc[modules.branch.eq(name)].itertuples(index=False):
            runs = matches.loc[matches.branch.eq(name) & matches.module_id.eq(row.module_id) & matches.effective_perturbation]
            retained = set(map(str, row.gene_ids)); means = {}
            counts = {}
            for mode, expected in [("edge_noise", 20), ("network_subsample", 20), ("algorithm_seed", 10)]:
                trial = runs.loc[runs["mode"].eq(mode)]; counts[mode]=len(trial)
                means[mode] = trial.matched_gene_jaccard.mean()
                current = {gene for gene in map(str, row.gene_ids) if sum(gene in set(x) for x in trial.matched_gene_ids)/expected >= .8}
                if mode != "algorithm_seed":
                    retained &= current
                else:
                    seed_retained = retained & current
                check(name+row.module_id+mode+"_count", len(trial)==expected)
                check(name+row.module_id+mode+"_mean", np.isclose(getattr(row, mode+"_mean_jaccard"), means[mode]))
            accepted = min(means.values()) >= .6 and len(retained)>=5 and len(seed_retained)>=5
            check(name+row.module_id+"_gate", bool(row.passes_graph_and_seed_gate)==accepted)
            check(name+row.module_id+"_core", set(row.stable_core_gene_ids)==retained)
    paths = pd.read_parquet(data / "explanation_paths.parquet")
    for row in paths.itertuples(index=False):
        scores = pd.read_parquet(out / "branches" / row.branch / "node_potentials.parquet").potential.to_numpy(float)
        valid = all(affinity[int(i),int(j)] > 0 and scores[int(i)]>scores[int(j)] and
                    np.isclose(affinity[int(i),int(j)]*(scores[int(i)]-scores[int(j)]), float(current))
                    for i,j,current in zip(row.node_indices[:-1],row.node_indices[1:],row.edge_currents))
        check("real_path:"+row.branch+":"+row.gene_id, valid)

    # Independently read all six original primary assay tables.
    raw1 = ROOT / "data/raw/cardio_functional_validation/functional_20261027_v1"
    raw2 = ROOT / "data/raw/cardio_new_sources/new_sources_20261027_v1"
    raw_tables = {}
    for endpoint, filename, sheet, required in [
        ("neutral_lipid_basal", "neutral_lipid_primary.xlsx", "1) Huh7_Genomic_Basal", {"#GeneID", "Symbol", "casTLE p-value"}),
        ("LDL_rich", "ldl_primary_table_S1.xlsx", "LP-rich_gene", {"id", "neg|fdr", "pos|fdr"}),
        ("LDL_depleted", "ldl_primary_table_S2.xlsx", "LP-deplete_gene", {"id", "neg|fdr", "pos|fdr"})]:
        if endpoint == "LDL_depleted":
            # Use the literal gene sheet name from the original workbook.
            import xml.etree.ElementTree as ET
            with zipfile.ZipFile(raw1 / filename) as archive:
                names = [s.attrib["name"] for s in ET.fromstring(archive.read("xl/workbook.xml")).findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet")]
            sheet = next(s for s in names if s.endswith("_gene"))
        raw_tables[endpoint] = sheet_table(read_xlsx_sheet(raw1 / filename, sheet), required)
    for number, endpoint in [(1,"HepG2_lovastatin_GI"),(2,"HeLa_lovastatin_GI")]:
        raw_tables[endpoint] = sheet_table(read_xlsx_sheet(raw2 / "cholesterol_screen.xlsx", f"Screen {number}_all"), {"Gene", "Vehicle", "Lovastatin", "Lovastatin - Vehicle"})
    with zipfile.ZipFile(raw2 / "lpa_preprint_supplements.zip") as archive, tempfile.TemporaryDirectory(prefix="cardio_verify_") as temp:
        workbook = Path(temp)/"media-1.xlsx"; workbook.write_bytes(archive.read("media-1.xlsx"))
        raw_tables["Huh7_Lpa_uptake"] = sheet_table(read_xlsx_sheet(workbook,"mageck_gene"), {"id", "neg|fdr", "pos|fdr"})
    official, aliases, ensembl = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in catalog.itertuples(index=False):
        official[str(row.gene_symbol).strip()].add(str(row.gene_id))
        for value in str(row.Synonyms).split("|"):
            if value.strip() and value.strip() != "-": aliases[value.strip()].add(str(row.gene_id))
        for value in str(row.dbXrefs).split("|"):
            if value.startswith("Ensembl:ENSG"): ensembl[value.split(":",1)[1].split(".")[0]].add(str(row.gene_id))
    expected_assays = {}
    for endpoint, raw in raw_tables.items():
        symbol = "Symbol" if endpoint=="neutral_lipid_basal" else "Gene" if "lovastatin" in endpoint else "id"
        if endpoint == "neutral_lipid_basal":
            probability = pd.to_numeric(raw["casTLE p-value"], errors="coerce").to_numpy(float)
            valid = np.isfinite(probability) & np.isfinite(pd.to_numeric(raw["casTLE Effect"],errors="coerce"))
            adj=np.full(len(raw),np.nan); finite=np.isfinite(probability)
            adj[finite]=false_discovery_control(probability[finite],method="bh")
            hits=adj<.05
        elif "lovastatin" in endpoint:
            a,z,d=[pd.to_numeric(raw[k],errors="coerce").to_numpy(float) for k in ["Vehicle","Lovastatin","Lovastatin - Vehicle"]]
            valid=np.isfinite(a)&np.isfinite(z)&np.isfinite(d)&np.isclose(d,z-a,rtol=0,atol=1e-8)
            hits=(z<=-.3)&(d<=-.2)
        else:
            a,z=[pd.to_numeric(raw[k],errors="coerce").to_numpy(float) for k in ["neg|fdr","pos|fdr"]]
            valid=np.isfinite(a)&np.isfinite(z)&(a>=0)&(a<=1)&(z>=0)&(z<=1)
            hits=(a<.05)|(z<.05)
        mappings,conflicts=[],[]
        for row in raw.to_dict("records"):
            key=str(row[symbol]).strip(); possible=official.get(key,set()) or aliases.get(key,set())
            gene=next(iter(possible)) if len(possible)==1 else None
            known=ensembl.get(str(row.get("#GeneID","")).split(".")[0],set()) if endpoint=="neutral_lipid_basal" else set()
            conflict=bool(known) and (len(known)!=1 or (gene is not None and gene not in known))
            mappings.append(gene);conflicts.append(conflict)
        mapped=pd.Series(mappings)
        eligible=mapped.notna()&~mapped.duplicated(keep=False)&valid&~np.asarray(conflicts)
        expected=dict(zip(mapped.loc[eligible],np.asarray(hits)[eligible]))
        full=pd.read_parquet(data/"assays"/(endpoint+"_all_rows.parquet"))
        observed=pd.read_parquet(data/"assays"/(endpoint+"_measured.parquet"))
        check(endpoint+"_source_rows",len(raw)==len(full))
        check(endpoint+"_mapping_exact",pd.Series(full.gene_id).fillna("").tolist()==mapped.fillna("").tolist())
        check(endpoint+"_eligibility_exact",np.array_equal(full.eligible_assay,eligible))
        check(endpoint+"_hits_exact",dict(zip(observed.gene_id,observed.assay_hit))==expected)
        expected_assays[endpoint]=expected
    tests=pd.read_parquet(data/"endpoint_method_tests.parquet")
    check("predeclared_statistical_family",len(tests)==98 and tests.test_type.value_counts().to_dict()=={"ranking":90,"module":8})
    recalculated=[]
    for row in tests.itertuples(index=False):
        assay=expected_assays[row.task]; measured=set(assay); positives={gene for gene,hit in assay.items() if hit}
        if row.test_type=="ranking":
            ranking=pd.read_parquet(ROOT/rk["rankings"][row.method]).sort_values("rank")
            order=ranking.gene_id.tolist()
            if row.scope=="measured_top": order=[g for g in order if g in measured]
            selected=set(order[:int(row.k)]) & measured
        else:
            module=modules.loc[modules.branch.eq("lipid")&modules.module_id.eq(row.method.removeprefix("lipid_"))].iloc[0]
            selected=set(module.gene_ids)&measured
        count,hit=len(selected),len(selected&positives)
        # Fisher's one-sided exact probability equals the production hypergeometric tail.
        contingency=[[hit,count-hit],[len(positives)-hit,len(measured)-len(positives)-count+hit]]
        probability=float(fisher_exact(contingency,alternative="greater").pvalue) if count else 1.
        check(f"hits:{row.task}:{row.method}:{row.scope}:{row.k}",hit==row.assay_hits_selected and count==row.measured_selected)
        check(f"p:{row.task}:{row.method}:{row.scope}:{row.k}",np.isclose(probability,row.enrichment_p_nominal,rtol=1e-10,atol=1e-14))
        recalculated.append(probability)
    check("BH98_independent",np.allclose(false_discovery_control(recalculated,method="bh"),tests.enrichment_q_joint98,rtol=1e-10,atol=1e-14))
    decision=json.loads((out/"algorithm_decision.json").read_text(encoding="utf-8"))
    check("no_unjustified_replacement_or_training",not decision["default_replaced"] and not decision["supervised_few_sample_model_fitted"] and not decision["clinical_effect_proven"])
    receipt={"utc":datetime.now(timezone.utc).isoformat(),"status":"passed","checks_passed":len(checks),"checks":checks,
             "raw_assays_reextracted":6,"independent_formula_reconstruction":True,"independent_statistics":"Fisher_exact_plus_SciPy_BH",
             "clinical_validation":False,"new_holdout":False}
    if write_receipt:
        write_json(out/"independent_verification.json",receipt)
    configure_logger().info("independent_verification=passed checks=%s",len(checks))
    return receipt


def main() -> None:
    """Run read-only checks and optionally save a new receipt."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/cardio_source_repair_cycle.yaml")
    parser.add_argument("--read-only",action="store_true")
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    completed=(ROOT/config["output"]/"completion_manifest.json").exists()
    verify(args.config,write_receipt=not args.read_only and not completed)


if __name__=="__main__":
    main()
