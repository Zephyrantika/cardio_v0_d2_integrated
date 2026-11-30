"""Integrate one bounded hepatic literature supplement and seal its actual scope."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))

import pandas as pd
from cardio_mechanism_system.hepatic_gapfill import read_article, extract_facts, attach_candidate_support
from cardio_mechanism_system.io import configure_logger, file_hash, write_json, runtime_versions
from run_cardio_candidate_specificity import verify_record

LOGGER = configure_logger()
CONFIG = ROOT/'configs/cardio_hepatic_gapfill.json'
CURATION = ROOT/'configs/cardio_hepatic_gapfill_facts.json'
C = json.loads(CONFIG.read_text(encoding='utf-8'))
CUR = json.loads(CURATION.read_text(encoding='utf-8'))
OUT = ROOT/'outputs/cardio_hepatic_gapfill'/C['run_id']
PROC = ROOT/'data/processed/cardio_hepatic_gapfill'/C['run_id']
RAW = ROOT/'data/raw/cardio_hepatic_gapfill'/C['run_id']
END = ROOT/'data/processed/cardio_endpoint_concordance/endpoint_concordance_20261106_v1'
CODE = [Path(__file__), ROOT/'scripts/acquire_cardio_hepatic_gapfill.py',
        ROOT/'scripts/verify_cardio_hepatic_gapfill.py', ROOT/'src/cardio_mechanism_system/hepatic_gapfill.py',
        ROOT/'tests/cardio_system/test_hepatic_gapfill.py']


def save(name: str, frame: pd.DataFrame) -> None:
    """Keep processed Parquet and review CSV in their respective directories."""
    frame.to_parquet(PROC/(name+'.parquet'), index=False)
    frame.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')


def validate_raw() -> list[Path]:
    """Verify every raw receipt, including search metadata and exclusion records."""
    files = []
    for receipt in sorted(RAW.glob('*.receipt.json')):
        content = json.loads(receipt.read_text(encoding='utf-8'))
        path = Path(str(receipt)[:-len('.receipt.json')])
        if file_hash(path) != content['sha256'] or path.stat().st_size != content['bytes']:
            raise ValueError('Raw receipt mismatch')
        files.extend([path, receipt])
    if not files:
        raise ValueError('Acquire public sources before analysis')
    return files


def freeze() -> None:
    """Freeze all inputs; record that source discovery and outcomes are retrospective."""
    OUT.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    parent = verify_record(ROOT/C['parent']/'completion_manifest.json')
    if parent['status'] != 'complete':
        raise ValueError('Parent cycle not complete')
    acquisition = verify_record(OUT/'acquisition_protocol.json')
    files = [CONFIG, CURATION, ROOT/C['candidate_cards'], ROOT/C['catalog'], ROOT/C['genetics'],
             END/'endpoint_facts.parquet', END/'assay_registry.parquet',
             OUT/'acquisition_protocol.json'] + validate_raw()
    inputs = {str(p.resolve()): file_hash(p) for p in files}
    inputs.update(acquisition['inputs'])
    path = OUT/'analysis_protocol.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old['inputs'] != inputs:
            amendment = OUT/'curation_regex_correction.json'
            previous = OUT/'analysis_protocol_initial_before_regex_correction.json'
            if not amendment.exists() or not previous.exists() or file_hash(previous) != file_hash(path):
                raise ValueError('Frozen inputs changed')
            allowed = str(CURATION.resolve())
            if {k: v for k, v in old['inputs'].items() if k != allowed} != {k: v for k, v in inputs.items() if k != allowed}:
                raise ValueError('Regex amendment changed unrelated input')
            write_json(path, {'inputs': inputs, 'runtime': runtime_versions(),
                             'created_utc': datetime.now(timezone.utc).isoformat(),
                             'retrospective': True, 'new_blind_validation': False,
                             'source_discovery_outcomes_already_seen': True,
                             'functional_data_used_for_training': False,
                             'amendment': str(amendment.resolve()),
                             'prior_protocol_sha256': file_hash(previous)})
        else:
            verify_record(path)
    else:
        write_json(path, {'inputs': inputs, 'runtime': runtime_versions(),
                         'created_utc': datetime.now(timezone.utc).isoformat(),
                         'retrospective': True, 'new_blind_validation': False,
                         'source_discovery_outcomes_already_seen': True,
                         'curation': 'manual_design_roles_with_automatic_exact_source_value_checks',
                         'functional_data_used_for_training': False})


def build() -> None:
    """Read source passages, audit mappings and extend the complete fixed card set."""
    sources, blocks, specs = [], [], []
    for study in CUR['studies']:
        paths = [RAW/(study['study_id']+ext) for ext in ['.xml', '.html']]
        paths = [p for p in paths if p.exists()]
        if len(paths) != 1:
            raise ValueError('Expected exactly one archived representation per paper')
        metadata, passages = read_article(paths[0], study['study_id'])
        metadata.update({'study_id': study['study_id'], 'pmcid': study['pmcid'],
                         'publication_status': study['publication_status'],
                         'source_path': str(paths[0].resolve()), 'raw_source_sha256': file_hash(paths[0]),
                         'role': 'targeted_partial_support_not_full_screen_or_program',
                         'new_blind_validation': False, 'raw_replicates_obtained': False,
                         'independence_from_old_assays': 'not_established'})
        sources.append(metadata)
        blocks.append(passages)
        specs.extend([dict(study['defaults'], **item, study_id=study['study_id']) for item in study['facts']])
    registry = pd.DataFrame(sources)
    if registry.doi.str.lower().duplicated().any() or registry.pmcid.duplicated().any():
        raise ValueError('Duplicate study representations')
    passages = pd.concat(blocks, ignore_index=True)
    catalog = pd.read_parquet(ROOT/C['catalog'])
    facts, mapping = extract_facts(specs, passages, catalog, registry)
    original = pd.read_csv(ROOT/C['candidate_cards'], dtype={'gene_id': str})
    cards = attach_candidate_support(original, facts)
    # The unchanged columns retain values, missingness, order and scientific gates.
    pd.testing.assert_frame_equal(original, cards[original.columns])
    focus = cards.loc[cards.supplement_fact_count.gt(0)].copy()
    genes = set(focus.gene_id)
    old = pd.read_parquet(END/'endpoint_facts.parquet')
    old['gene_id'] = old.gene_id.astype(str)
    assays = pd.read_parquet(END/'assay_registry.parquet')
    old = old.loc[old.gene_id.isin(genes)].merge(assays, on='assay_id', validate='many_to_one')
    old['symbol'] = old.gene_id.map(original.drop_duplicates('gene_id').set_index('gene_id').symbol)
    old['comparison_role'] = 'context_and_intervention_matched_review_only_no_pooled_effect_or_new_hit_rule'
    genetics = pd.read_parquet(ROOT/C['genetics'])
    genetics['gene_id'] = genetics.gene_id.astype(str)
    genetics = genetics.loc[genetics.gene_id.isin(genes)].copy()
    genetics['matches_lipid_trait'] = genetics.trait.eq('lipid')
    genetics['gene_expression_direction_from_L2G'] = 'unknown_unsigned_priority'
    # Different traits in a combined query are not interchangeable support.
    for name, table in [('source_registry', registry), ('source_passages', passages),
                        ('functional_supplement', facts), ('symbol_mapping', mapping),
                        ('candidate_cards', cards), ('focus_cards', focus),
                        ('existing_uptake_crosscheck', old), ('focus_genetic_facts', genetics)]:
        save(name, table)

    rejected = []
    for accession, expected, reason in [
        ('GSE202265', 'lymphoblastoid cell lines', 'p53_genotype_and_nutlin_in_LCL_not_PLTP_KD_hepatic_RNA'),
        ('GSE156857', 'transfected plasmid reporter', 'STARR_MPRA_reporter_RNA_not_endogenous_SORT1_KD_transcriptome')]:
        text = gzip.decompress((RAW/(accession+'_family.soft.gz')).read_bytes()).decode('utf-8')
        lines = text.splitlines()
        samples = sum(line.startswith('^SAMPLE =') for line in lines)
        if expected not in text:
            raise ValueError('GEO exclusion no longer source-grounded')
        rejected.append({'source': accession, 'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+accession,
                         'sample_count': samples, 'decision': 'not_eligible_as_candidate_perturbation_RNA',
                         'reason': reason, 'source_design': '\n'.join(line for line in lines
                            if line.startswith(('!Series_overall_design', '!Series_title', '!Sample_source_name_ch1'))),
                         'interpretation': 'not_disease_negative_not_proof_no_useful_data_exists'})
    figshare = json.loads((RAW/'figshare_search.json').read_text(encoding='utf-8'))
    rejected.append({'source': 'LIPG2025_Figshare', 'url': 'https://figshare.com/s/c372d7fc44d1ff124c75',
                     'sample_count': None, 'decision': 'numeric_replicate_files_not_obtained',
                     'reason': 'linked_page_browser_403_proxy_empty_response_exact_title_API_search_no_results',
                     'source_design': f'exact_title_search_results={len(figshare)}',
                     'interpretation': 'source_means_only_no_n_inferred_from_10000_flow_events'})
    save('source_eligibility_audit', pd.DataFrame(rejected))

    # This bounded PubMed retrieval is a searchable metadata archive, not a systematic review.
    hits = []
    root = ET.parse(RAW/'pubmed_records.xml').getroot()
    for article in root.findall('PubmedArticle'):
        art = article.find('MedlineCitation/Article')
        date = art.find('Journal/JournalIssue/PubDate')
        hits.append({'pmid': article.findtext('MedlineCitation/PMID'),
                     'title': ''.join(art.find('ArticleTitle').itertext()),
                     'journal_date': normal_date(date),
                     'doi': next((x.text for x in article.findall('.//ArticleId') if x.get('IdType') == 'doi'), ''),
                     'abstract': ' '.join(''.join(x.itertext()) for x in art.findall('Abstract/AbstractText')),
                     'review_depth': 'retrieved_metadata_and_abstract_not_all_fulltext_reviewed',
                     'decision': 'search_archive_not_an_eligibility_verdict'})
    ids = json.loads((RAW/'pubmed_search.json').read_text(encoding='utf-8'))['esearchresult']['idlist']
    if set(ids) != {x['pmid'] for x in hits}:
        raise ValueError('PubMed search records missing or extra')
    save('pubmed_search_hits', pd.DataFrame(hits))
    counts = {
        'input_candidate_cards': len(original), 'output_candidate_cards': len(cards),
        'distinct_candidate_genes': cards.gene_id.nunique(),
        'curated_fact_specs': len(specs), 'output_functional_facts': len(facts),
        'removed_fact_specs': len(specs)-len(facts), 'unresolved_symbols': int(mapping.gene_id.isna().sum()),
        'source_studies': len(registry), 'source_passages': len(passages),
        'new_support_query_gene_cards': len(focus), 'new_support_distinct_genes': len(genes),
        'focus_symbols': sorted(set(focus.symbol)),
        'new_full_perturbation_transcriptomes': 0, 'new_complete_mechanisms': 0,
        'pubmed_hits_archived': len(hits), 'GEO_sources_checked': 2,
        'old_uptake_records_retained': len(old), 'new_blind_validation': False,
        'matched_lipid_genetic_records': int(genetics.matches_lipid_trait.sum()),
        'non_lipid_genetic_records_retained_separately': int((~genetics.matches_lipid_trait).sum()),
        'default_model_replaced': False,
    }
    write_json(OUT/'transformation_counts.json', counts)
    report(cards, facts, registry, old, genetics, counts)
    outputs = {str(path.resolve()): file_hash(path) for folder in [OUT, PROC] for path in folder.glob('*')
               if path.is_file() and path.suffix in {'.csv', '.parquet', '.md'} }
    outputs[str((OUT/'transformation_counts.json').resolve())] = file_hash(OUT/'transformation_counts.json')
    write_json(OUT/'analysis_complete.json', {'status': 'complete', 'outputs': outputs,
               'implementation': {str(path.resolve()): file_hash(path) for path in CODE}})
    LOGGER.info('hepatic gapfill analysed facts=%s supported_genes=%s preserved_cards=%s', len(facts), len(genes), len(cards))


def normal_date(element: ET.Element | None) -> str:
    """Keep partial PubMed dates without inventing a missing month or day."""
    return normalise_whitespace(' '.join(element.itertext())) if element is not None else ''


def normalise_whitespace(text: str) -> str:
    return ' '.join(text.split())


def report(cards: pd.DataFrame, facts: pd.DataFrame, sources: pd.DataFrame, old: pd.DataFrame,
           genetics: pd.DataFrame, counts: dict) -> None:
    """Explain new subchains, retained nulls and the gaps still blocking draft goals."""
    lines = ['# 肝细胞公开证据补充：本轮实际结果', '',
             f'已保存3篇原文，提取{len(facts)}条带来源定位的功能事实（含对照和未检出变化），为原有4个独立候选补上部分证据，覆盖8条查询—基因卡。原141条卡、104个独立基因完整保留。', '',
             '| 原有候选 | 本轮补到什么 | 仍缺什么 |', '|---|---|---|',
             '| PLTP | HepG2稳定shRNA敲低：LDL摄取增加67±16%（均值±SD，3次独立实验）；LDLR mRNA增加27%；总LDLR蛋白约1.9倍，来自代表性免疫印迹。 | 未取得完整扰动转录组；未做LDLR阻断/救援，不能证明蛋白变化中介了摄取；现有遗传记录是CRP相关，不能替代LDL遗传支持。 |',
             '| LIPG | 过表达在LDLR缺失HepG2中促进摄取，作者描述接近2倍；肝素酶和泛脂肪酶抑制剂可降低该条件下摄取。 | 正常HepG2摄取反而下降16%；摄取速率在正常细胞中未检出变化（p=0.37）。尚未取得原始重复，文本未明确重复数；当前来源是预印本。 |',
             '| SORT1 | 20名原代肝细胞供者中，6名位点杂合子相对14名主要等位基因纯合子表达10.5倍；编辑rs12740374次要等位基因序列后表达下降11%。 | 编辑位点不是敲低SORT1；同位点还影响PSRC1；未测同批样本的LDL摄取或完整程序。 |',
             '| PSRC1 | 同一个原代肝细胞位点编辑实验中表达下降20%。 | 这是被测表达基因，不是被直接敲低的靶基因；不能据此认定其为位点的唯一功能基因。 |', '',
             'PLTP的摄取、mRNA和蛋白来自同一论文中的平行实验，不是三项独立研究，也不是同一细胞的联合测量。蛋白数字是总蛋白，不是细胞表面受体数。论文中的PCSK9剂量响应未检出PLTP敲低改变外源PCSK9敏感性（p=0.2）；不能把PLTP结果写成已证实的PCSK9介导机制。', '',
             'SORT1/PSRC1的位点编辑来自6名供者、共19对培养观察，19对不是19名独立患者。iPSC来源类肝细胞中的对应qPCR比较未检出相同强度：SORT1为1.7倍、p=0.15；PSRC1 p=0.94。说明细胞背景会影响能否复现，不能只保留显著的原代结果。两基因共享位点与实验，不增加独立研究数。', '',
             'LIPG的细胞表面LDL结合未检出随过表达改变；HSPG阻断也会影响未过表达细胞的残余摄取，THL是泛脂肪酶抑制剂。因此可作为条件依赖的功能支持，不能宣称已经唯一锁定受体或证明完整中介。原文结果段部分图号与图注不一致，事实表保留相应提示。', '',
             '## 和旧数据如何衔接', '',
             '新增资料只作为外部补充层：原表型输入→原网络模块/路径→原候选→按细胞、干预和终点分开的公开支持。补充不回填训练图、不改变排名、不解除原表型门槛；联合脂质—炎症查询中的补充只覆盖脂质这一项。', '',
             '| 基因 | 现有LDL遗传优先级L2G | 原核心筛选的二元检出 / 提供二元判定的研究 | 新增来源篇数 |',
             '|---|---:|---:|---:|']
    for symbol in ['PLTP', 'LIPG', 'SORT1', 'PSRC1']:
        card = cards.loc[cards['query'].eq('lipid') & cards.symbol.eq(symbol)].iloc[0]
        genes = genetics.loc[genetics.gene_id.eq(card.gene_id) & genetics.matches_lipid_trait]
        score = f'{genes.l2g_score.max():.4f}' if len(genes) else '现有来源无匹配记录'
        measured = old.loc[old.gene_id.eq(card.gene_id) & old.study_role.eq('core_hepatic')]
        detected = measured.loc[measured.detected_increase.fillna(False) | measured.detected_decrease.fillna(False), 'study_id'].nunique()
        n = measured.loc[measured.binary_defined.fillna(False), 'study_id'].nunique()
        continuous = measured.loc[~measured.binary_defined.fillna(False), 'study_id'].nunique()
        lines.append(f'| {symbol} | {score} | {detected}/{n}；另{continuous}项只提供连续分数 | 1 |')
    lines += ['', 'L2G是不带方向的基因优先级，不能推断升高或降低基因表达是否改善LDL。SORT1/PSRC1的原文给出位点调控表达方向，但本轮未做GWAS与QTL共定位。PLTP在联合查询中曾有0.8728的遗传分数，对应炎症/CRP，脂质表中不能借用。', '',
              '原有核心筛选没有为这4个基因提供作者定义的二元检出。Lucero为连续分数，没有二元检出规则；未检出也不等于确认无功能。新文献与旧筛选干预方式、细胞背景及条件不同，因此分别保留。此次不是全基因组复筛，不能计算或声称算法精度提高。', '',
              '## 本轮没有接错的数据', '',
              '- GSE202265：标题含PLTP，但实际RNA测序是p53变异、nutlin处理的淋巴细胞，排除为肝细胞PLTP扰动RNA。',
              '- GSE156857：SORT1相关RNA来自STARR/MPRA报告载体，排除为内源基因的完整扰动转录组。',
              '- LIPG论文的Figshare链接本轮未取得可解析的原始数值文件。保留原文报告值，不把流式1万个事件当生物学重复。', '',
              'PubMed一次有界查询取得27条元数据及摘要，另通过论文入口补充原文。未对27篇全部完成全文资格评审，不声称系统综述、穷尽检索，或证明其他数据不存在。', '',
              '## 按draft目前推进到哪里', '',
              '这次补上了两种有用的局部连接：PLTP“干预—中间蛋白—LDL摄取”，以及SORT1/PSRC1“调控位点—原代肝细胞表达”；LIPG提供条件依赖的摄取与阻断支持。完整扰动转录组新增0份，完整机制仍为0，原模块表型针对性门槛仍未通过；尚未把遗传、细胞程序和摄取串成完整一致链。', '',
              '下一项最有价值的输入是覆盖PLTP/LIPG或该调控位点、对照与重复明确的肝细胞完整转录组，或PLTP敲低后进行LDLR阻断/救援且同时测摄取的实验。若继续使用公开数据，应先取得这样的匹配材料再开下一轮计算；更换排序算法目前无法补上这些测量。私有数据接入入口继续使用docs/cardio_cohort_gateway.md。', '',
              '## 复核与文件', '',
              '所有数字是作者报告值；没有重新运行这些湿实验，也没有用缺失的重复估计p值。分析完成后执行独立来源/数值复核和全项目pytest；完成状态以completion_manifest.json及pytest_receipt.json为准。', '',
              '- functional_supplement.csv：原文定位、数值、细胞、干预、对照和重复解释。',
              '- candidate_cards.csv：完整141条候选卡，新增补充字段。',
              '- existing_uptake_crosscheck.csv：这4个基因的旧功能数据逐条件交叉核对。',
              '- focus_genetic_facts.csv：遗传支持按脂质与炎症性状分开。',
              '- source_eligibility_audit.csv / pubmed_search_hits.csv：数据适用性与本轮检索档案。', '',
              '原文：']
    for row in sources.itertuples(index=False):
        lines.append(f'- [{row.study_id}：{row.title}](https://pmc.ncbi.nlm.nih.gov/articles/{row.pmcid}/)，{row.publication_status}，DOI {row.doi}。')
    (OUT/'report_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (OUT/'read_first_zh.md').write_text(
        '# 本次补充了什么\n\n已经把3篇公开原文接入项目，为PLTP、LIPG、SORT1、PSRC1这4个已有候选补上部分肝细胞证据。\n\n'
        '最有用的是PLTP：敲低后，作者测到LDLR总蛋白增加、LDL摄取增加，给出了一个可以继续检验的机制环节。'
        'LIPG则提醒我们必须区分正常细胞与LDLR缺失细胞，两个背景效果不同。SORT1和PSRC1补到的是遗传位点影响表达，不能当成直接敲基因后影响摄取。\n\n'
        '这次改善的是候选证据的连贯性和可追溯性；完整细胞程序仍缺，暂时不能说精度提高或机制已证实。'
        '原141条候选卡和不显著结果均保留，补充材料进入外部证据层。\n\n'
        f'[具体数值、对照与下一步]({(OUT/"report_zh.md").as_posix()})\n', encoding='utf-8')


def finish() -> None:
    """Require independent review and full tests, then publish local review links."""
    completed = verify_record(OUT/'analysis_complete.json')
    expected = {str(p.resolve()): file_hash(p) for p in CODE}
    if completed['implementation'] != expected:
        raise ValueError('Implementation changed after analysis; rebuild analysis before sealing')
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/verify_cardio_hepatic_gapfill.py')],
                   cwd=ROOT, check=True)
    log = OUT/'pytest_full.log'
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q', '-p', 'no:cacheprovider'],
                                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Full pytest failed; see '+str(log))
    write_json(OUT/'pytest_receipt.json', {'returncode': result.returncode,
               'command': '.venv/python.exe -X utf8 -m pytest -q -p no:cacheprovider',
               'outputs': {str(log.resolve()): file_hash(log)},
               'implementation': expected})
    protocol = verify_record(OUT/'analysis_protocol.json')
    entry = ROOT/'CARDIO_HEPATIC_GAPFILL_ENTRY.md'
    entry.write_text('# 肝细胞公开证据补充已完成\n\n2026-11-06\n\n'
        f'[先读通俗版]({(OUT/"read_first_zh.md").as_posix()}) · [完整结果]({(OUT/"report_zh.md").as_posix()}) · '
        f'[141条候选卡]({(OUT/"candidate_cards.csv").as_posix()})\n\n'
        '3篇原文、25条功能事实，为PLTP/LIPG/SORT1/PSRC1四个既有候选补充部分支持。'
        'LIPG是预印本且作用依赖LDLR状态；位点编辑不等同于敲低SORT1/PSRC1。未新增完整扰动转录组或完整机制。\n\n'
        '运行`.venv/python.exe -X utf8 scripts/run_cardio_hepatic_gapfill.py`；完成后只读验证。\n', encoding='utf-8')
    current = ROOT/'CARDIO_CURRENT_ENTRY.md'
    text = current.read_text(encoding='utf-8')
    update = ('2026-11-06 [肝细胞公开证据补充完成](D:/projects/phenotype-network-v0/CARDIO_HEPATIC_GAPFILL_ENTRY.md)：'
              '3篇原文、25条含对照的功能事实，PLTP/LIPG/SORT1/PSRC1四个候选获得部分支持；141条卡保留，完整机制仍0。\n\n')
    if update not in text:
        current.write_text(text.replace('\n\n', '\n\n'+update, 1), encoding='utf-8')
    outputs = {str(p.resolve()): file_hash(p) for folder in [OUT, PROC, RAW] for p in folder.rglob('*')
               if p.is_file() and p.name != 'completion_manifest.json'}
    outputs.update({str(p.resolve()): file_hash(p) for p in CODE+[CONFIG, CURATION, entry]})
    write_json(OUT/'completion_manifest.json', {'status': 'complete', 'inputs': protocol['inputs'],
               'outputs': outputs, 'created_utc': datetime.now(timezone.utc).isoformat(),
               'default_model_replaced': False, 'new_blind_validation': False,
               'new_complete_mechanisms': 0, 'new_full_perturbation_transcriptomes': 0})
    verify_record(OUT/'completion_manifest.json')
    LOGGER.info('hepatic gapfill complete artifacts=%s', len(outputs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if (OUT/'completion_manifest.json').exists():
        seal = verify_record(OUT/'completion_manifest.json')
        LOGGER.info('hepatic gapfill verified_read_only artifacts=%s', len(seal['outputs']))
        return
    if args.verify_only:
        raise ValueError('Cycle not complete')
    freeze()
    build()
    if not args.analysis_only:
        finish()


if __name__ == '__main__':
    main()
