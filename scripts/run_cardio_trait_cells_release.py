"""Continue the finite public trait/cell cycle, or verify its completed release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = os.pathsep.join(str(ROOT / p) for p in
    ['.venv/Library/bin', '.venv/Scripts', '.venv']) + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src'))
from cardio_mechanism_system.modular_pilot import digest_file, save_json

SCRIPTS = ['acquire_cardio_trait_cells.py', 'prepare_cardio_trait_cells.py',
    'run_cardio_trait_cells_mechanism.py', 'score_cardio_trait_cells_hiphive.py',
    'evaluate_cardio_trait_cells.py', 'report_cardio_trait_cells.py', 'run_cardio_trait_cells_release.py']
STAGES = ['reference_preparation', 'scdrs', 'candidates', 'gene_assignment_null',
          'stability', 'explanations', 'hiphive', 'evaluation', 'report']


def verify(path: Path) -> None:
    data = json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs', 'outputs']:
        for name, sha in data.get(role, {}).items():
            if not Path(name).is_file() or digest_file(Path(name)) != sha:
                raise ValueError('Registered file changed: ' + name)


class Release:
    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_trait_cells.json'
        self.c = json.loads(self.config.read_text(encoding='utf8'))
        self.proc, self.out = [ROOT / self.c[k] for k in ['processed', 'output']]
        self.out.mkdir(parents=True, exist_ok=True)

    def command(self, name: str, *, isolated: bool = False) -> None:
        python = ROOT / ('.external_envs/cardio_trait_cells/Scripts/python.exe' if isolated else '.venv/python.exe')
        with (self.out / (Path(name).stem + '_release.log')).open('w', encoding='utf8') as stream:
            run = subprocess.run([str(python), '-X', 'utf8', str(ROOT / 'scripts' / name)], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, timeout=10800,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if run.returncode: raise RuntimeError('Stage failed; inspect release log for ' + name)

    def tests(self) -> None:
        files = {p for folder in ['src', 'tests'] for p in (ROOT / folder).rglob('*.py')}
        files.update(ROOT / 'scripts' / s for s in SCRIPTS)
        files.add(self.config)
        sources = {str(p.resolve()): digest_file(p) for p in sorted(files)}
        receipt, log = self.out / 'full_test_receipt.json', self.out / 'pytest_full.log'
        if receipt.exists() and log.exists():
            old = json.loads(receipt.read_text(encoding='utf8'))
            if old['sources'] == sources and old['log_sha256'] == digest_file(log) and old['exit_code'] == 0:
                return
        with log.open('w', encoding='utf8') as stream:
            run = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q'], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, timeout=1200,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if run.returncode: raise RuntimeError('Full pytest gate failed; inspect pytest_full.log')
        match = re.search(r'(\d+) passed', log.read_text(encoding='utf8', errors='replace'))
        if match is None: raise ValueError('No completed full test count')
        save_json(receipt, {'exit_code': 0, 'sources': sources, 'tests_passed': int(match.group(1)),
            'command': '.venv/python.exe -m pytest -q', 'log_sha256': digest_file(log)})

    def publish(self) -> None:
        a = json.loads((self.out / 'scientific_audit.json').read_text(encoding='utf8'))
        tests = json.loads((self.out / 'full_test_receipt.json').read_text(encoding='utf8'))
        out = self.out.as_posix()
        (ROOT / 'CARDIO_TRAIT_CELLS_ENTRY.md').write_text('\n'.join([
            '# 心血管项目：性状遗传证据与斑块细胞对照', '',
            '2026-11-02；状态：本轮有限公开数据比较已完成并封存。', '',
            f'[易懂版]({out}/summary_easy_zh.md) · [完整对照与限制]({out}/report_zh.md)', '',
            f'新增公开斑块图谱、官方scDRS实际运行、A/B/C三组网络、99次随机对照、50次/组稳定性、当前查询HiPhive、节点/路径及同实测总体功能评估。'
            f'原势能复算最大误差{a["baseline_potential_max_error"]:.3g}；稳定候选{a["structurally_stable_modules"]}个；'
            f'同时通过新基因证据随机对照{a["stable_and_gene_assignment_pass_modules"]}个。', '',
            f'上述通过条目去重后只有{a["unique_gene_sets_among_stable_gene_assignment_candidates"]}个基因集合，全部由嗅觉受体组成。'
            '同位点/家族影响尚未排除，不能作为免疫代谢机制发现。', '',
            f'对原方案的{a["functional_comparisons_vs_A"]}项AP差值中，{a["positive_descriptive_CI_vs_A"]}项描述区间高于0。'
            '完整方向、幅度及全部负结果见报告。没有自动替换默认算法；不代表患者准确率或已验证致病机制。', '',
            f'完整测试{tests["tests_passed"]}项通过。', '',
            '在项目目录运行`.venv/python.exe scripts/run_cardio_trait_cells_release.py`可续跑；完成后同命令仅核验封存。'
            '`--stage verify`显式只读核验。', '',
            '[固定方案](D:/projects/phenotype-network-v0/docs/cardio_trait_cells_plan_20261102.md) · '
            '[私有接入](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)', '']), encoding='utf8')
        current = ROOT / 'CARDIO_CURRENT_ENTRY.md'
        content = current.read_text(encoding='utf8')
        prefix = ('2026-11-02 [性状遗传与斑块细胞A/B/C比较已完成](D:/projects/phenotype-network-v0/CARDIO_TRAIT_CELLS_ENTRY.md)：'
            '官方scDRS、当前查询HiPhive、随机对照、稳定性及功能比较均已落表并封存；实际收益和限制见新入口。科学默认值未自动替换。\n\n')
        if prefix not in content:
            content = content.replace('# 心血管项目：当前接续入口\n\n', '# 心血管项目：当前接续入口\n\n' + prefix, 1)
            current.write_text(content, encoding='utf8')

    def run(self) -> None:
        manifest = self.out / 'completion_manifest.json'
        if manifest.exists():
            verify(manifest); verify(ROOT / self.c['parent_seal'])
            logging.info('trait_cells_release_verified_read_only'); return
        verify(ROOT / self.c['parent_seal'])
        for stage, name, isolated in [
            ('reference_preparation', 'acquire_cardio_trait_cells.py', False),
            ('scdrs', 'prepare_cardio_trait_cells.py', True),
            ('explanations', 'run_cardio_trait_cells_mechanism.py', False),
            ('hiphive', 'score_cardio_trait_cells_hiphive.py', False),
            ('evaluation', 'evaluate_cardio_trait_cells.py', False)]:
            receipt = self.out / (stage + '_complete.json')
            if not receipt.exists(): self.command(name, isolated=isolated)
            if receipt.exists(): verify(receipt)
        self.command('report_cardio_trait_cells.py')
        self.tests()
        for stage in STAGES: verify(self.out / (stage + '_complete.json'))
        inputs = {}
        for p in self.out.glob('*protocol.json'):
            inputs.update(json.loads(p.read_text(encoding='utf8')).get('inputs', {}))
        code = [self.config, ROOT / 'docs/cardio_trait_cells_plan_20261102.md',
            ROOT / self.c['candidate_catalog'],
            ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet']
        code += [ROOT / 'scripts' / name for name in SCRIPTS]
        code += [p for folder in ['src', 'tests'] for p in (ROOT / folder).rglob('*.py')]
        inputs.update({str(p.resolve()): digest_file(p) for p in code})
        save_json(self.out / 'runtime_versions.json', {'python': sys.version,
            'primary': {p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'igraph', 'leidenalg']},
            'scdrs_environment': '.external_envs/cardio_trait_cells',
            'scientific_defaults_replaced': False})
        outputs = {str(p.resolve()): digest_file(p) for folder in [self.proc, self.out]
            for p in folder.rglob('*') if p.is_file() and p.name != 'completion_manifest.json'
            and p.suffix not in ['.log', '.pid']}
        save_json(manifest, {'release_id': self.c['release_id'], 'status': 'complete',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs, 'outputs': outputs,
            'private_data_used': False, 'clinical_accuracy_or_causation_claimed': False,
            'scientific_defaults_replaced': False, 'official_scDRS_executed': True})
        verify(manifest)
        self.publish()
        logging.info('trait_cells_release_complete')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['all', 'tests', 'verify'], default='all')
    args = parser.parse_args(); release = Release()
    if args.stage == 'tests': release.tests()
    elif args.stage == 'verify':
        verify(release.out / 'completion_manifest.json'); verify(ROOT / release.c['parent_seal'])
        logging.info('trait_cells_release_verified_read_only')
    else: release.run()
