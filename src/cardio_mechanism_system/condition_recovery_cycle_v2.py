"""Bounded recovery and independent functional-channel experiment on local data."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html import unescape
import json
import logging
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from cardio_mechanism_system.conditional_functional import METHODS, annotate_cultures, compatibility_matrix, directional_prior
from cardio_mechanism_system.context_effect import complete_metrics, frozen_scores
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.endpoint_concordance import endpoint_directions
from cardio_mechanism_system.identity_recovery import recover_identities
from cardio_mechanism_system.io import file_hash, runtime_versions, write_json
from cardio_mechanism_system.joint_cycle import relative_hashes, verify_hashes
from cardio_mechanism_system.study_functional_prior import diffuse_positive_prior, ppi_transition, shuffled_prior
from phenotype_network_v0.data.gene_catalog import read_human_gene_table

LOGGER = logging.getLogger(__name__)


class ConditionRecoveryCycle(ContextEffectCycle):
    """Retain source audits and isolate predictions by complete publication."""

    def __init__(self, root: Path, config: Path) -> None:
        self.root, self.config_path = root.resolve(), config.resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proc, self.out = (self.root/self.c[key] for key in ("processed", "output"))
        for folder in (self.proc, self.out):
            if not folder.resolve().is_relative_to(self.root) or folder.resolve().is_relative_to(self.root/"data/raw"):
                raise ValueError("Unsafe recovery output path")
            folder.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}
        self.counts: list[dict[str, Any]] = []

    def _verified_cultures(self, registry: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Keep exact primary-method passages and conservative assay signatures."""
        paths = {study:self.input(path) for study, path in self.c["culture_sources"].items()}
        html = paths["Emmer2021"].read_text(encoding="utf-8")
        emmer = []
        anchors = ["article1.body1.sec4.sec1.p1", "article1.body1.sec4.sec2.p1"]
        for anchor in anchors:
            match = re.search(r'<a id="'+re.escape(anchor)+r'"[^>]*></a><p>(.*?)</p>', html, re.DOTALL)
            if match is None:
                raise ValueError("Missing primary Emmer methods anchor")
            emmer.append(unescape(re.sub(r"<[^>]+>", "", match.group(1))))
        if not all(x in " ".join(emmer) for x in ["10% FBS", "day 13", "day 14", "4 μg/mL", "1 hr"]):
            raise ValueError("Emmer primary culture evidence differs")
        description = json.loads(paths["Goedeke2021"].read_text(encoding="utf-8"))
        protocol = description["PC_AssayContainer"][0]["assay"]["descr"]["protocol"][2]
        if not all(x in protocol for x in ["10% LPDS", "48 h", "30 microg", "8 h"]):
            raise ValueError("Goedeke primary culture evidence differs")
        hamilton = "".join(ET.parse(paths["Hamilton2023"]).findall(".//p")[118].itertext())
        if not all(x in hamilton for x in ["10% FBS", "serum-starved condition", "4-6 hours", "BODIPY"]):
            raise ValueError("Hamilton primary culture evidence differs")
        definitions = {
            "LDL_rich":("Emmer2021", "DMEM_10pct_FBS_until_day14;serum_free_DMEM_DyLight549_LDL_4ugml_1h", ";".join(anchors), "\n".join(emmer)),
            "LDL_depleted":("Emmer2021", "DMEM_10pct_lipoprotein_depleted_FCS_day13_to14;serum_free_DMEM_DyLight549_LDL_4ugml_1h", ";".join(anchors), "\n".join(emmer)),
            "goedeke2021":("Goedeke2021", "DMEM_10pct_LPDS_RNAi48h;LPDS_DiI_LDL_30ugml_8h", "PC_AssayContainer[0].assay.descr.protocol[2]", protocol),
        }
        rows = []
        for assay in registry.itertuples(index=False):
            if assay.study_id == "Hamilton2023":
                medium = "DMEM_10pct_FBS" if "_SER_" in assay.condition else "optiMEM" if "_SS_" in assay.condition else None
                if medium is None:
                    raise ValueError("Unrecognized Hamilton serum condition")
                definitions[assay.assay_id] = ("Hamilton2023", medium+"_overnight;optiMEM_BODIPY_LDL_2.5ugml_4to6h", ".//p[118] (zero-based)", hamilton)
            if assay.assay_id in definitions:
                study, signature, locator, excerpt = definitions[assay.assay_id]
                rows.append(dict(assay_id=assay.assay_id, verified_culture=signature,
                    source_path=paths[study].relative_to(self.root).as_posix(), source_sha256=file_hash(paths[study]),
                    source_locator=locator, source_excerpt=excerpt))
        evidence = pd.DataFrame(rows)
        return annotate_cultures(registry, evidence), evidence

    def freeze(self) -> None:
        """Freeze the retrospective protocol, code and all historical artifacts."""
        if self.done("freeze"):
            return
        for name in [self.config_path, self.c["plan"], "AGENTS.md", "CARDIO_CONDITION_RECOVERY_V2_ENTRY.md",
                "src/cardio_mechanism_system/condition_recovery_cycle_v2.py", "scripts/run_cardio_condition_recovery_v2.py",
                "tests/cardio_system/test_condition_recovery_v2.py",
                "docs/cardio_condition_recovery_plan_20261117.md",
                "docs/cardio_module_optimization_order_20261117.md",
                "outputs/cardio_condition_recovery/condition_recovery_20261117_v1/freeze_complete.json",
                "src/cardio_mechanism_system/identity_recovery.py", "src/cardio_mechanism_system/conditional_functional.py",
                "src/cardio_mechanism_system/condition_recovery_cycle.py", "scripts/run_cardio_condition_recovery.py",
                "tests/cardio_system/test_condition_recovery.py", "src/phenotype_network_v0/data/gene_catalog.py"]:
            self.input(name)
        parent = json.loads(self.input(self.c["parent"]).read_text(encoding="utf-8"))
        verify_hashes(self.root, parent["inputs"])
        verify_hashes(self.root, parent["outputs"])
        self.inputs.update(parent["inputs"])
        self.inputs.update(parent["outputs"])
        for key in ["gene_info", "gene_history", "hgnc"]:
            path = self.input(self.c[key])
            receipt = Path(str(path)+".receipt.json")
            if receipt.exists():
                data = json.loads(self.input(receipt).read_text(encoding="utf-8"))
                expected = data.get("sha256", data.get("fingerprint", {}).get("sha256"))
                if not expected or file_hash(path) != expected:
                    raise ValueError("Official reference receipt differs: "+key)
        path = self.out/"protocol_frozen.json"
        write_json(path, dict(config=self.c, created_utc=datetime.now(timezone.utc).isoformat(),
            retrospective_previously_exposed=True, new_blind_validation=False, new_downloads=False,
            methods=list(METHODS), strict_missing_metadata_policy="ineligible", parameter_search=False))
        self.count("parent_seal", len(parent["inputs"])+len(parent["outputs"]), len(parent["inputs"])+len(parent["outputs"]))
        self.complete("freeze", [path])

    def prepare(self) -> None:
        """Recover identifiers with source-only rules and preserve changed membership."""
        if self.done("prepare"):
            return
        history, history_audit, qc = read_human_gene_table(self.input(self.c["gene_history"]),
            required={"tax_id", "GeneID", "Discontinued_GeneID", "Discontinued_Symbol"})
        info, info_audit, info_qc = read_human_gene_table(self.input(self.c["gene_info"]), required={"tax_id", "GeneID", "Symbol"})
        catalog = self.read(self.c["catalog"])
        expected = set(info.loc[info.type_of_gene.ne("biological-region"), "GeneID"])
        if set(catalog.gene_id) != expected:
            raise ValueError("Frozen human gene catalog differs from official non-region scope")
        hgnc = pd.read_csv(self.input(self.c["hgnc"]), sep="\t", dtype=str, keep_default_na=False)
        facts = self.read(self.c["data_processed"]+"/functional_endpoint_facts.parquet")
        registry = self.read(self.c["data_processed"]+"/functional_assay_registry.parquet")
        paths = [self.save("reference_history_stream_audit", history_audit), self.save("reference_info_stream_audit", info_audit)]
        blocks, accounting, changes, checks = [], [], [], []
        for assay in ["LDL_rich", "LDL_depleted", "goedeke2021"]:
            raw = self.read(self.c["audit_processed"]+"/raw_audit/"+assay+".parquet")
            raw["original_numeric_valid"] = raw.numeric_valid
            effect = pd.to_numeric(raw.effect if assay == "goedeke2021" else raw["neg|lfc"], errors="coerce")
            raw["numeric_valid"] = raw.numeric_valid & np.isfinite(effect)
            audit = recover_identities(raw, catalog, history, hgnc)
            selected = audit.loc[audit.recovered_eligible].reset_index(drop=True)
            effect = pd.to_numeric(selected.effect if assay == "goedeke2021" else selected["neg|lfc"]).to_numpy(float)
            if assay == "goedeke2021":
                endpoint = endpoint_directions(effect, binary_kind="author_hit_signed", hit=selected.author_hit.to_numpy(bool))
                endpoint["author_hit"] = selected.author_hit.to_numpy(bool)
                endpoint["decrease_fdr"], endpoint["increase_fdr"] = np.nan, np.nan
                source_rows = selected.source_row.to_numpy()
            else:
                decrease, increase = (pd.to_numeric(selected[c]).to_numpy(float) for c in ["neg|fdr", "pos|fdr"])
                endpoint = endpoint_directions(effect, binary_kind="directional_fdr", decrease_fdr=decrease, increase_fdr=increase)
                endpoint["author_hit"] = (decrease < .05) | (increase < .05)
                endpoint["decrease_fdr"], endpoint["increase_fdr"] = decrease, increase
                source_rows = selected.source_excel_row.to_numpy()
            endpoint["gene_id"] = selected.gene_id.to_numpy()
            endpoint["source_record"], endpoint["source_row"] = selected.source_record.to_numpy(), source_rows
            endpoint["source_symbol"], endpoint["source_page"] = selected.original_symbol.to_numpy(), np.nan
            endpoint["assay_id"] = assay
            endpoint = endpoint.merge(registry, on="assay_id", validate="many_to_one")
            endpoint["same_database_facts_not_independent_experiments"] = True
            endpoint["source_id"], endpoint["context_id"] = assay, endpoint.cell_context+":"+endpoint.condition
            endpoint["role"], endpoint["confirmed_biological_negative"] = "development_endpoint", False
            endpoint["outcome_state"] = np.where(endpoint.author_hit, "author_hit", "measured_not_detected_not_disease_negative")
            endpoint["identity_decision"] = selected.identity_decision.to_numpy()
            old = facts.loc[facts.assay_id.eq(assay)]
            old_genes, new_genes = set(old.gene_id), set(endpoint.gene_id)
            both = old.merge(endpoint, on="gene_id", suffixes=("_old", "_new"), validate="one_to_one")
            same = all(np.array_equal(both[c+"_old"].to_numpy(), both[c+"_new"].to_numpy())
                for c in ["detected_increase", "detected_decrease", "author_hit"])
            same_effect = np.allclose(both.effect_old, both.effect_new, rtol=0, atol=1e-12)
            if not same or not same_effect:
                raise ValueError("Recovery changed source endpoint on common genes: "+assay)
            checks.append(dict(assay=assay, common_genes=len(both), author_states_unchanged=same, source_effect_unchanged=bool(same_effect)))
            added, removed = new_genes-old_genes, old_genes-new_genes
            for action, genes in [("added", added), ("removed", removed)]:
                ref = endpoint if action == "added" else old
                part = ref.loc[ref.gene_id.isin(genes), ["assay_id", "gene_id", "source_record", "source_symbol", "author_hit"]].copy()
                part["source_record"] = part.source_record.astype(str)
                part["membership_action"] = action
                changes.append(part)
            accounting.append(dict(assay=assay, source_rows=len(audit), historical_genes=len(old), repaired_genes=len(endpoint),
                added_genes=len(added), removed_genes=len(removed), common_genes=len(both),
                historical_hits=int(old.author_hit.sum()), repaired_hits=int(endpoint.author_hit.sum()),
                added_author_hits=int(endpoint.loc[endpoint.gene_id.isin(added), "author_hit"].sum()),
                removed_author_hits=int(old.loc[old.gene_id.isin(removed), "author_hit"].sum()),
                newly_eligible_records=int(audit.newly_eligible_record.sum()), lost_legacy_records=int(audit.lost_legacy_record.sum()),
                excluded_records=int((~audit.recovered_eligible).sum()), unresolved_identifiers=int(audit.gene_id.isna().sum())))
            paths.append(self.save("raw_audit/"+assay, audit))
            blocks.append(endpoint)
            self.count("identity_recovery_"+assay, len(audit), len(endpoint), int(audit.gene_id.isna().sum()))
        repaired = pd.concat([facts.loc[~facts.assay_id.isin(["LDL_rich", "LDL_depleted", "goedeke2021"])], *blocks], ignore_index=True)
        for frame in (facts, repaired):
            frame["source_record"] = frame.source_record.astype(str)
        if repaired.duplicated(["assay_id", "gene_id"]).any() or not repaired.gene_id.isin(catalog.gene_id).all():
            raise ValueError("Invalid repaired functional identity")
        registry, culture_evidence = self._verified_cultures(registry)
        matrix = compatibility_matrix(registry)
        paths += [self.save("historical_facts", facts), self.save("repaired_facts", repaired),
            self.save("culture_source_evidence", culture_evidence, readable=True),
            self.save("assay_registry", registry), self.save("condition_compatibility", matrix, readable=True),
            self.save("recovery_accounting", pd.DataFrame(accounting), readable=True),
            self.save("membership_changes", pd.concat(changes, ignore_index=True), readable=True),
            self.save("common_source_checks", pd.DataFrame(checks), readable=True)]
        self.count("human_history_stream", qc["input_records"], qc["output_records"], qc["unresolved_identifiers"])
        self.count("human_info_stream", info_qc["input_records"], info_qc["output_records"], info_qc["unresolved_identifiers"])
        self.count("functional_fact_version", len(facts), len(repaired))
        self.count("ordered_assay_pairs", len(registry)**2, len(matrix))
        self.count("primary_culture_resolution", len(registry), len(culture_evidence), int(registry.verified_culture.eq("unknown").sum()))
        self.complete("prepare", paths, new_independent_studies=0, original_labels_overridden=False)

    def predict(self) -> None:
        """Freeze independent direction channels before reading target outcomes."""
        if self.done("predict"):
            return
        features = self.read(self.c["context_processed"]+"/context_features.parquet")
        nodes = self.read(self.c["graph"]+"/node_map.parquet")
        matrix = load_npz(self.input(self.c["graph"]+"/A_gene_gene.npz")).tocsr()
        if matrix.shape != (len(nodes), len(nodes)) or not np.array_equal(nodes.node_index, np.arange(len(nodes))):
            raise ValueError("PPI dimensions differ")
        transition = ppi_transition(matrix)
        ix = features.gene_id.map(nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index)
        if ix.isna().any():
            raise ValueError("Candidate absent from graph")
        ix = ix.to_numpy(int)
        registry = self.read(self.proc/"assay_registry.parquet")
        compatibility = self.read(self.proc/"condition_compatibility.parquet")
        paths, ledger, prediction_index, solver = [], [], [], []
        cached: dict[tuple[Any, ...], str] = {}
        for version in ["historical", "repaired"]:
            facts_path = self.input(self.proc/(version+"_facts.parquet"))
            for target in registry.itertuples(index=False):
                row = compatibility.loc[compatibility.target_assay.eq(target.assay_id)]
                allowed = {policy:row.loc[row[column], "source_assay"].tolist() for policy, column in [
                    ("pooled", "pooled_diagnostic_eligible"), ("same_cell", "same_cell_exploratory_eligible"), ("strict", "strict_eligible")]}
                key = (version, target.study_id, target.cell_context, *(tuple(allowed[k]) for k in allowed))
                for direction in ["any", "increase", "decrease"]:
                    cache_key = (*key, direction)
                    if cache_key not in cached:
                        digest = hashlib.sha256(json.dumps(cache_key).encode()).hexdigest()[:12]
                        name = version+"_"+target.study_id+"_"+direction+"_"+digest
                        output = pd.DataFrame(dict(gene_id=features.gene_id.to_numpy()))
                        for policy, ids in allowed.items():
                            training = pd.read_parquet(facts_path, filters=[("assay_id", "in", ids)]) if ids else pd.DataFrame({
                                "study_id":pd.Series(dtype=str), "assay_id":pd.Series(dtype=str), "gene_id":pd.Series(dtype=str),
                                "binary_defined":pd.Series(dtype=bool), "detected_increase":pd.Series(dtype=bool),
                                "detected_decrease":pd.Series(dtype=bool)})
                            prior, details = directional_prior(training, features.gene_id, heldout_study=target.study_id,
                                allowed_assays=ids, direction=direction)
                            ledger.append(dict(prediction_id=name, data_version=version, target_study=target.study_id,
                                target_cell=target.cell_context, policy=policy, **details))
                            source = np.zeros(len(nodes))
                            source[ix] = prior.source_value.to_numpy(float)
                            values = np.zeros(len(nodes))
                            if details["available"]:
                                values, diag = diffuse_positive_prior(transition, source, **self.c["solver"])
                                solver.append(dict(prediction_id=name, policy=policy, **diag))
                            output[policy+"_lookup"] = prior.source_value.to_numpy(float)
                            output[policy+"_PPI"] = values[ix]
                            output[policy+"_available"] = details["available"]
                            if policy == "pooled":
                                output["training_any_positive"] = prior.training_any_positive.to_numpy(bool)
                            if policy == "same_cell":
                                paired_digest = hashlib.sha256(json.dumps(cache_key[1:]).encode()).hexdigest()
                                shuffled = shuffled_prior(prior.source_value.to_numpy(float), features.degree_stratum.to_numpy(),
                                    seed=self.c["seed"]+int(paired_digest[:7], 16))
                                source[ix] = shuffled
                                control = np.zeros(len(nodes))
                                if details["available"]:
                                    control, _ = diffuse_positive_prior(transition, source, **self.c["solver"])
                                output["same_cell_shuffled_PPI"] = control[ix]
                        output["heldout_study_used_for_training"] = False
                        paths.append(self.save("predictions/"+name, output))
                        cached[cache_key] = name
                    prediction_index.append(dict(data_version=version, target_assay=target.assay_id, direction=direction,
                        prediction_id=cached[cache_key]))
                LOGGER.info("condition_recovery_prediction version=%s assay=%s", version, target.assay_id)
        paths += [self.save("training_source_ledger", pd.DataFrame(ledger), readable=True),
            self.save("prediction_index", pd.DataFrame(prediction_index)), self.save("solver_diagnostics", pd.DataFrame(solver))]
        frozen = self.out/"predictions_frozen.json"
        write_json(frozen, dict(inputs=self.inputs.copy(), outputs=relative_hashes(self.root, paths),
            created_utc=datetime.now(timezone.utc).isoformat(), parameter_search=False, target_label_rows_in_training=0))
        self.count("directional_prediction_tables", len(cached), len(cached))
        self.complete("predict", [*paths, frozen], target_outcomes_used_for_prediction=False)

    def evaluate(self) -> None:
        """Compare unchanged and repaired universes without hiding denominator changes."""
        if self.done("evaluate"):
            return
        frozen = json.loads(self.input(self.out/"predictions_frozen.json").read_text(encoding="utf-8"))
        verify_hashes(self.root, frozen["inputs"])
        verify_hashes(self.root, frozen["outputs"])
        historical, repaired = (self.read(self.proc/(v+"_facts.parquet")) for v in ["historical", "repaired"])
        registry = self.read(self.proc/"assay_registry.parquet")
        index = self.read(self.proc/"prediction_index.parquet")
        qfeatures = {q:self.read(self.c["context_processed"]+"/features/"+q+".parquet").set_index("gene_id", drop=False) for q in self.c["queries"]}
        metrics, continuous, predictions = [], [], {}
        for assay in registry.itertuples(index=False):
            old, new = (f.loc[f.assay_id.eq(assay.assay_id)].reset_index(drop=True) for f in [historical, repaired])
            common = old.loc[old.gene_id.isin(new.gene_id)].reset_index(drop=True)
            for version in ["historical", "repaired"]:
                for direction in ["any", "increase", "decrease"]:
                    prediction_id = index.loc[index.data_version.eq(version)&index.target_assay.eq(assay.assay_id)&index.direction.eq(direction), "prediction_id"].item()
                    if prediction_id not in predictions:
                        predictions[prediction_id] = self.read(self.proc/"predictions"/(prediction_id+".parquet")).set_index("gene_id")
                    for universe, target in [("historical_full", old), ("repaired_full", new), ("paired_common", common)]:
                        if target.empty:
                            continue
                        p = predictions[prediction_id].reindex(target.gene_id)
                        if p.pooled_PPI.isna().any():
                            raise ValueError("Target missing full-catalog prediction")
                        scopes = {"all_measured":np.ones(len(target), bool), "no_borrowed_positive":~p.training_any_positive.to_numpy(bool)}
                        for query in self.c["queries"]:
                            scores = {m:p[m].to_numpy(float) for m in METHODS if not m.startswith("C0_")}
                            baseline, _ = frozen_scores(qfeatures[query], cell=assay.cell_context, weight=.2)
                            for method, original in [("C0_reference", "C0_original"), ("C0_expression_reference", "C0_expression_fixed")]:
                                scores[method] = pd.Series(baseline[original], index=qfeatures[query].index).reindex(target.gene_id).to_numpy(float)
                            for scope, mask in scopes.items():
                                if not mask.any():
                                    continue
                                labels = (target.detected_increase|target.detected_decrease) if direction == "any" else target["detected_"+direction]
                                meta = dict(data_version=version, query=query, assay=assay.assay_id, study_id=assay.study_id,
                                    direction=direction, universe=universe, scope=scope, previously_exposed=True,
                                    new_blind_validation=False, target_study_used_for_training=False)
                                for method, values in scores.items():
                                    policy = "strict" if method.startswith("strict") else "same_cell" if method.startswith("same_cell") else "pooled"
                                    available = True if method.startswith("C0_") else bool(p[policy+"_available"].iloc[0])
                                    if assay.binary_kind != "none":
                                        record = complete_metrics(target.gene_id.to_numpy()[mask], labels.to_numpy(bool)[mask], values[mask], top_k=self.c["evaluation"]["top_k"])
                                        metrics.append({**meta, "method":method, "channel_available":available, **record})
                                    elif direction == "any":
                                        effects = target.effect.to_numpy(float)[mask]
                                        continuous.append({**meta, "method":method, "channel_available":available,
                                            "measured_genes":int(mask.sum()), "signed_effect_spearman":rank_correlation(pd.Series(values[mask]), pd.Series(effects)),
                                            "absolute_effect_spearman":rank_correlation(pd.Series(values[mask]), pd.Series(np.abs(effects))), "binary_rule_invented":False})
            LOGGER.info("condition_recovery_evaluated assay=%s", assay.assay_id)
        result = pd.DataFrame(metrics)
        old_metrics = self.read(self.c["historical_metrics"])
        baseline = result.loc[result.data_version.eq("historical")&result.universe.eq("historical_full")&result.scope.eq("all_measured")&result.method.eq("C0_reference")]
        comparison = baseline.merge(old_metrics.loc[old_metrics.scope.eq("all_measured")&old_metrics.method.eq("C0_original")],
            on=["query", "assay", "direction"], suffixes=("", "_old"), validate="one_to_one")
        checks = pd.DataFrame([dict(metric=c, groups=len(comparison), exact=np.array_equal(comparison[c], comparison[c+"_old"], equal_nan=True))
            for c in ["AP", "measured_genes", "assay_hits", "top10_hits", "top20_hits", "top100_hits", "top500_hits", "recall_at_500", "first_hit_rank", "positive_rank_median"]])
        if len(comparison) != 66 or not checks.exact.all():
            raise ValueError("Historical C0 reproduction differs")
        self.count("binary_metric_rows", len(result), len(result))
        self.complete("evaluate", [self.save("functional_metrics", result, readable=True),
            self.save("continuous_metrics", pd.DataFrame(continuous), readable=True),
            self.save("baseline_reproduction", checks, readable=True)], original_C0_exact_groups=66)

    def decide(self) -> None:
        """Apply the prerequisite and stop instead of searching fusion weights."""
        if self.done("decision"):
            return
        matrix = self.read(self.proc/"condition_compatibility.parquet")
        ledger = self.read(self.proc/"training_source_ledger.parquet")
        strict = ledger.loc[ledger.policy.eq("strict")&ledger.data_version.eq("repaired")]
        has_core = all(strict.loc[strict.target_study.eq(s), "available"].any() for s in ["Emmer2021", "Goedeke2021"])
        path = self.out/"decision.json"
        write_json(path, dict(strict_cross_study_pairs=int(matrix.strict_eligible.sum()),
            strict_available_for_both_core_studies=bool(has_core), fusion_eligible=False,
            fusion_run=False, default_changed=False, new_independent_studies=0,
            reason="strict_compatible_core_training_absent" if not has_core else "independent_performance_gate_requires_review",
            next_action="retain_C0_qualify_condition_matched_complete_functional_study", parameter_search=False))
        self.complete("decision", [path], fusion_executed=False, default_changed=False)

    def report(self) -> None:
        """Include both historical Top500 definitions and the complete new results."""
        if self.done("report"):
            return
        counts = self.read(self.proc/"recovery_accounting.parquet")
        metrics = self.read(self.proc/"functional_metrics.parquet")
        decision = json.loads(self.input(self.out/"decision.json").read_text(encoding="utf-8"))
        tests = json.loads(self.input(self.out/"pytest_receipt.json").read_text(encoding="utf-8"))
        lines = ["# 身份恢复与条件化功能通道：实际结果", "", "本轮只使用本地官方快照；原作者标签、历史封存和默认C0保留。现有筛选均已暴露，属于开发复核。", "",
            "## 数据恢复", "", "| 条件 | 原合格 | 新合格 | 新增基因 | 移出基因 | 原命中 | 新命中 | 新增命中 | 移出命中 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in counts.itertuples(index=False):
            lines.append(f"| {r.assay} | {r.historical_genes} | {r.repaired_genes} | {r.added_genes} | {r.removed_genes} | {r.historical_hits} | {r.repaired_hits} | {r.added_author_hits} | {r.removed_author_hits} |")
        lines += ["", "新增官方映射后，多个源记录落到同一基因时全部排除，所以原合格记录也可能移出；这不是挑选最佳测量。完整源记录与去向见raw_audit和membership_changes。共同基因的原作者方向/分类及原效应逐项一致。新增记录不等于新实验，独立研究新增0。", "",
            "## 先澄清此前的十几个与9个", "", "Goedeke降低摄取方向的历史C0 Top500=13、表达重排=15，旧PoPS CAD=14、L2融合=12。Emmer LDL-rich任一方向的C0 Top500=9。两项筛选的受测总体、作者命中和方向不同，不能写成版本从十几个退到9个。下面同时给出这两项主对照，其他13条件/方向完整存表。", ""]
        focus = metrics.loc[metrics["query"].eq("lipid")&metrics.universe.eq("historical_full")&metrics.scope.eq("all_measured")]
        for assay, direction in [("LDL_rich", "any"), ("goedeke2021", "decrease")]:
            lines += [f"## 固定历史总体：{assay} / {direction}", "", "| 训练数据 | 方法 | 实测 | 命中 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 | 通道可用 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
            for r in focus.loc[focus.assay.eq(assay)&focus.direction.eq(direction)].itertuples(index=False):
                lines.append(f"| {r.data_version} | {r.method} | {r.measured_genes} | {r.assay_hits} | {r.AP:.8f} | {r.top10_hits} | {r.top20_hits} | {r.top100_hits} | {r.top500_hits} | {r.recall_at_500:.5f} | {r.first_hit_rank} | {r.positive_rank_median} | {r.channel_available} |")
        lines += ["", "## 条件资格和接入决定", "", f"严格跨研究可用条件对={decision['strict_cross_study_pairs']}；两项核心全基因组研究均有严格训练通道={decision['strict_available_for_both_core_studies']}。Emmer、Goedeke及Hamilton的11条件保留原方法培养段落、定位和哈希；Lucero及Kraehling的主筛选培养未完成核对，保持unknown，不借用其后续实验条件。Emmer与Goedeke虽同为HuH7，但KO/RNAi、培养及LDL浓度/暴露时长均不同，不能严格合并。Hamilton定向库不进入同细胞核心通道。",
            "严格通道无合格输入时全零分用于保留完整候选，并明确channel_available=False，不能解释成模型已验证或新阴性。混合旧式通道仅作对照，增加/降低方向分别计算，不挑有利方向。",
            f"融合执行={decision['fusion_run']}；默认改变={decision['default_changed']}。缺严格可比训练证据时，停止调融合权重。先补有完整受测总体、同细胞/干预/培养和作者规则的功能研究，再单独冻结新实验。", "",
            "## 怎样比较数据版本", "", "functional_metrics.csv保留historical_full（原总体）、repaired_full（新总体）、paired_common（共同总体），再各列all_measured与no_borrowed_positive。每个范围中的所有方法使用相同目标基因；跨总体的AP变化不能直接称算法提升。原C0的66组指标全部精确复现。",
            "查表与传播分开；无借用阳性范围排除其他训练论文任一方向已命中基因。连续终点仍是原连续效应，未生成二元阈值。固定一次打乱仅为诊断，不提供置换显著性或独立验证。", "",
            "## 验收与迁移", "", f"全套测试：{tests['summary']}。本轮未重算机制模块，不继承旧表型特异性或因果结论。",
            "执行python scripts/run_cardio_condition_recovery_v2.py；封存后相同命令只读核验，--stage verify可单独核验。迁移复制completion_manifest.json全部相对输入/输出及环境依赖。", ""]
        path = self.out/"report_zh.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        self.complete("report", [path])

    def seal(self) -> None:
        """Seal the complete new package without altering any parent receipt."""
        for stage in ["freeze", "prepare", "predict", "evaluate", "decision", "test", "report"]:
            if not self.done(stage):
                raise ValueError("Incomplete recovery stage "+stage)
        paths = [p for folder in (self.proc, self.out) for p in folder.rglob("*") if p.is_file() and p.name != "completion_manifest.json"]
        write_json(self.out/"completion_manifest.json", dict(run_id=self.c["run_id"], inputs=self.inputs,
            outputs=relative_hashes(self.root, paths), runtime=runtime_versions(), default_changed=False,
            author_labels_overridden=False, new_independent_studies=0, new_blind_validation=False, fusion_run=False))
        self.verify()

    def run(self, stage: str = "all") -> None:
        """Finish the bounded authorized workflow, or verify an already sealed run."""
        if stage == "verify" or (self.out/"completion_manifest.json").exists():
            self.verify()
            return
        stages = dict(freeze=self.freeze, prepare=self.prepare, predict=self.predict, evaluate=self.evaluate,
            decision=self.decide, test=self.tests, report=self.report)
        if stage != "all" and stage not in stages:
            raise ValueError("Unknown recovery stage")
        for name, action in stages.items():
            action()
            if stage == name:
                return
        self.seal()
