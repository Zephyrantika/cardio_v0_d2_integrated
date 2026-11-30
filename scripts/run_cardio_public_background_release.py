"""Finish one public-data cycle; completed releases only verify registered bytes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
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
from cardio_mechanism_system.io import configure_logger

SCRIPTS = ['acquire_cardio_public_background.py', 'recover_cardio_public_background.py',
    'prepare_cardio_public_background.py', 'repair_cardio_public_labels.py', 'run_cardio_public_background.py',
    'evaluate_cardio_public_background.py', 'report_cardio_public_background.py',
    'run_cardio_public_background_release.py']


def verify_manifest(path: Path) -> None:
    """Check both frozen dependencies and outputs, without writing them."""
    value = json.loads(path.read_text(encoding='utf8'))
    for role in ['inputs', 'outputs']:
        for name, sha in value.get(role, {}).items():
            if not Path(name).exists() or digest_file(Path(name)) != sha:
                raise ValueError('Missing/changed registered file: ' + name)


class Release:
    """Persistent stage receipts permit continuation without new authorization."""

    def __init__(self) -> None:
        self.config = ROOT / 'configs/cardio_public_background.json'
        self.c = json.loads(self.config.read_text(encoding='utf8'))
        self.out, self.proc = ROOT / self.c['output'], ROOT / self.c['processed']
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = configure_logger()

    def command(self, name: str) -> None:
        """Run missing work with bounded runtime and a dedicated log."""
        with (self.out / (Path(name).stem + '.log')).open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-X', 'utf8', str(ROOT / 'scripts' / name)],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=7200,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode: raise RuntimeError('Stage failed; inspect log: ' + name)

    def tests(self) -> None:
        """Reuse a full test pass only when all relevant source bytes match."""
        files = {p for folder in ['src', 'tests'] for p in (ROOT / folder).rglob('*.py')}
        files.update(ROOT / 'scripts' / s for s in SCRIPTS); files.add(self.config)
        sources = {str(p.resolve()): digest_file(p) for p in sorted(files)}
        receipt, log = self.out / 'full_test_receipt.json', self.out / 'pytest_full.log'
        if receipt.exists() and log.exists():
            old = json.loads(receipt.read_text(encoding='utf8'))
            if old['sources'] == sources and old['log_sha256'] == digest_file(log) and old['exit_code'] == 0: return
        with log.open('w', encoding='utf8') as stream:
            result = subprocess.run([str(ROOT / '.venv/python.exe'), '-m', 'pytest', '-q'], cwd=ROOT,
                stdout=stream, stderr=subprocess.STDOUT, timeout=900,
                env=dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'))
        if result.returncode: raise RuntimeError('Full tests failed')
        message = log.read_text(encoding='utf8', errors='replace')
        count = re.search(r'(\d+) passed', message)
        save_json(receipt, {'exit_code': 0, 'sources': sources, 'tests_passed': int(count.group(1)) if count else None,
            'command': '.venv/python.exe -m pytest -q', 'log_sha256': digest_file(log),
            'warnings': 'inspect_log_Windows_pytest_cache_warning_if_present'})

    def publish(self) -> None:
        """Publish the current result while retaining old completed records."""
        out = str(self.out).replace('\\', '/')
        report = json.loads((self.out / 'scientific_audit.json').read_text(encoding='utf8'))
        entry = ROOT / 'CARDIO_PUBLIC_BACKGROUND_ENTRY.md'
        entry.write_text('\n'.join(['# 心血管项目：公开数据方案执行结果', '',
            '2026-11-01。状态：S0–S5已完成并封存。仅使用公开数据。', '',
            f'[易懂版]({out}/summary_easy_zh.md) · [完整报告及算法比较]({out}/report_zh.md)', '',
            f'本轮完成背景校正对照、50次/画像/方法稳定性重复、来源与输入检查、节点路径和公开复核。8项画像×方法对照均未通过表型检验，同时满足计算验收的模块{report["combined_computationally_qualified_modules"]}个。没有证据支持替换默认算法。', '',
            '新增GSE180082的80人hg38全血表达，公开年龄缺失，仅性别调整补充；GSE180081的hg38表达未取得，两中心复核未完成。分类模型本轮未重新训练。', '',
            '运行`.venv/python.exe scripts/run_cardio_public_background_release.py`可续跑；封存后只读核验。', '',
            '[原方案](D:/projects/phenotype-network-v0/docs/cardio_draft_execution_plan_20261101.md) · [私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)', '']), encoding='utf8')
        current = ROOT / 'CARDIO_CURRENT_ENTRY.md'
        content = current.read_text(encoding='utf8')
        prefix = ('2026-11-01 [公开数据方案已执行完成](D:/projects/phenotype-network-v0/CARDIO_PUBLIC_BACKGROUND_ENTRY.md)：'
            '背景校正未确立优势，联合计算验收0个；新增80人公开全血表达及固定模块复核，年龄缺失限制已记录。'
            '原算法保留，完整S0–S5结果、测试和封存见新入口。下方“方案待执行”为历史记录。\n\n')
        if prefix not in content:
            marker = '# 心血管项目：当前接续入口\n\n'
            content = content.replace(marker, marker + prefix, 1)
            current.write_text(content, encoding='utf8')

    def run(self) -> None:
        """Execute remaining public work continuously, then test and seal."""
        manifest = self.out / 'completion_manifest.json'
        if manifest.exists():
            verify_manifest(manifest); verify_manifest(ROOT / self.c['parent_seal'])
            self.log.info('public_background_release_verified_read_only'); return
        verify_manifest(ROOT / self.c['parent_seal'])
        for receipt, script in [
            ('public_acquisition_complete.json', 'acquire_cardio_public_background.py'),
            ('public_acquisition_recovery_complete.json', 'recover_cardio_public_background.py'),
            ('new_cohort_preprocessing_complete.json', 'prepare_cardio_public_background.py'),
            ('new_cohort_labelrepair_complete.json', 'repair_cardio_public_labels.py'),
            ('S3_complete.json', 'run_cardio_public_background.py'),
            ('S4_labelrepair_complete.json', 'evaluate_cardio_public_background.py')]:
            if not (self.out / receipt).exists(): self.command(script)
        for stage in ['S0', 'S1', 'S2', 'S3', 'S4_labelrepair']:
            verify_manifest(self.out / (stage + '_complete.json'))
        self.command('report_cardio_public_background.py')
        self.tests()
        # Inputs are the union of each stage's frozen contract, including raw data.
        inputs = {}
        for path in self.out.glob('*protocol.json'):
            if path.name == 'external_protocol.json': continue  # superseded, retained as rejected evidence
            inputs.update(json.loads(path.read_text(encoding='utf8')).get('inputs', {}))
        for p in [self.config] + [ROOT / 'scripts' / s for s in SCRIPTS]: inputs[str(p.resolve())] = digest_file(p)
        versions = {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'igraph', 'leidenalg']}
        save_json(self.out / 'runtime_versions.json', {'python': sys.version, **versions})
        outputs = {str(p.resolve()): digest_file(p) for folder in [self.proc, self.out]
                   for p in folder.rglob('*') if p.is_file() and p.name != 'completion_manifest.json' and p.suffix != '.log'}
        save_json(manifest, {'release_id': self.c['release_id'], 'status': 'complete',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs, 'outputs': outputs,
            'scientific_defaults_replaced': False, 'private_data_used': False,
            'new_scientific_experiments_executed': True, 'causal_or_clinical_validation_claimed': False,
            'new_prediction_models_trained': False})
        verify_manifest(manifest)
        self.publish()
        self.log.info('public_background_release_complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'tests', 'verify'], default='all')
    args = parser.parse_args(); release = Release()
    if args.stage == 'tests': release.tests()
    elif args.stage == 'verify':
        verify_manifest(release.out / 'completion_manifest.json'); verify_manifest(ROOT / release.c['parent_seal'])
        release.log.info('public_background_release_verified_read_only')
    else: release.run()
