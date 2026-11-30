"""Scientific gates and standalone runner argument isolation."""
import json
from pathlib import Path
import runpy
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]


def gate_checker(tmp_path, monkeypatch, *, sr_pass=True, authorized=False,
                 behavior_status='PASS', behavior_protocol='original_behavior_sr_td',
                 baseline_protocol='original_behavior_sr_td', protocol_overrides=None):
    module = runpy.run_path(str(ROOT/'phase_05_memory_decay/src/run.py'))
    check = module['check_gate']
    monkeypatch.setitem(check.__globals__, 'ROOT', tmp_path)
    for phase, value in [('phase_03_replication', {'SR': {'status':'PASS' if sr_pass else 'FAIL'}}),
                         ('phase_03_5_behavior_replication', {'status': behavior_status,
                                                              'baseline_protocol': behavior_protocol}),
                         ('phase_04_recovery', {'status':'FAIL','allow_memory_decay':False,
                                                'alpha_rmse':.35,'gamma_rmse':.21})]:
        folder = tmp_path/phase/'results'
        folder.mkdir(parents=True)
        (folder/'validation.json').write_text(json.dumps(value))
    (tmp_path/'config').mkdir()
    config = {
        'baseline_protocol': baseline_protocol,
        'decay_protocol': 'sr_behavior_two_memory_decay_v1',
        'policy': 'epsilon_greedy',
        'update': 'TD_lambda',
        'trace_lambda': .5,
        'epsilon_initial': .11,
        'epsilon_decrement_before_trial': .01,
        'max_steps': 45,
        'decay_scope': 'simulation_and_human_history',
        'allow_exploratory_after_failed_recovery': authorized,
        'authorization': ('User explicitly requested the original-behavior decay sweep after recovery failure was reported.'
                          if authorized else None),
    }
    config.update(protocol_overrides or {})
    (tmp_path/'config/memory_decay_protocol.json').write_text(json.dumps(config))
    return check


def test_failed_recovery_blocks_memory_without_authorization(tmp_path, monkeypatch):
    check = gate_checker(tmp_path, monkeypatch)
    report = check()
    assert report['execution_status'] == 'BLOCKED'
    assert not report['allowed_to_run']
    assert not report['recovery_passed']
    assert report['behavior_replication_passed']
    assert report['baseline_protocol_matches']
    assert report['protocol_implemented']
    assert not report['exploratory_authorized']
    assert not (tmp_path/'phase_05_memory_decay/results/memory_decay_simulation.csv').exists()


def test_authorized_original_behavior_decay_preserves_failed_recovery(tmp_path, monkeypatch):
    check = gate_checker(tmp_path, monkeypatch, authorized=True)
    recovery_path = tmp_path/'phase_04_recovery/results/validation.json'
    before = recovery_path.read_bytes()
    report = check()
    assert report['allowed_to_run']
    assert report['execution_status'] == 'READY_EXPLORATORY'
    assert report['exploratory_authorized']
    assert not report['recovery_passed']
    assert report['behavior_replication_passed']
    assert report['baseline_protocol_matches']
    assert report['protocol_implemented']
    assert recovery_path.read_bytes() == before
    stored = json.loads(recovery_path.read_text())
    assert stored['status'] == 'FAIL'
    assert not stored['allow_memory_decay']


@pytest.mark.parametrize('field,value', [
    ('decay_protocol', 'unimplemented_decay_v2'),
    ('decay_protocol', None),
    ('policy', 'softmax_beta_1'),
    ('update', 'TD0'),
    ('trace_lambda', 0.),
    ('epsilon_initial', .2),
    ('epsilon_decrement_before_trial', 0.),
    ('max_steps', 90),
    ('decay_scope', 'simulation_only'),
    ('decay_scope', None),
])
def test_authorization_cannot_enable_unsupported_decay_protocol(tmp_path, monkeypatch, field, value):
    check = gate_checker(tmp_path, monkeypatch, authorized=True,
                         protocol_overrides={field: value})
    report = check()
    assert report['execution_status'] == 'BLOCKED'
    assert not report['allowed_to_run']
    assert report['exploratory_authorized']
    assert report['behavior_replication_passed']
    assert report['baseline_protocol_matches']
    assert not report['protocol_implemented']


def test_original_behavior_pass_does_not_reauthorize_legacy_decay(tmp_path, monkeypatch):
    check = gate_checker(tmp_path, monkeypatch, authorized=True,
                         baseline_protocol='likelihood_softmax_td0')
    report = check()
    assert not report['allowed_to_run']
    assert report['execution_status'] == 'BLOCKED'
    assert report['behavior_replication_passed']
    assert not report['baseline_protocol_matches']


@pytest.mark.parametrize('status,protocol', [
    ('FAIL', 'original_behavior_sr_td'),
    ('PARTIAL', 'original_behavior_sr_td'),
    ('PASS', 'likelihood_softmax_td0'),
])
def test_memory_gate_requires_original_behavior_replication(tmp_path, monkeypatch, status, protocol):
    check = gate_checker(tmp_path, monkeypatch, authorized=True,
                         behavior_status=status, behavior_protocol=protocol)
    report = check()
    assert not report['allowed_to_run']
    assert report['execution_status'] == 'BLOCKED'
    assert not report['behavior_replication_passed']


def test_exploratory_authorization_cannot_bypass_sr_replication(tmp_path, monkeypatch):
    check = gate_checker(tmp_path, monkeypatch, authorized=True, sr_pass=False)
    report = check()
    assert not report['allowed_to_run']
    assert report['execution_status'] == 'BLOCKED'


def test_gate_checks_do_not_overwrite_completed_experiment_report(tmp_path, monkeypatch):
    check = gate_checker(tmp_path, monkeypatch, authorized=True)
    folder = tmp_path/'phase_05_memory_decay/results'
    folder.mkdir(parents=True)
    completed = {'status':'PARTIAL', 'execution_status':'EXPLORATORY', 'simulation_executed':True}
    path = folder/'validation.json'
    path.write_text(json.dumps(completed))
    before = path.read_bytes()
    check()
    assert path.read_bytes() == before
    assert (folder/'gate_status.json').exists()


def test_phase_runner_does_not_leak_parent_arguments(tmp_path, monkeypatch):
    module = runpy.run_path(str(ROOT/'scripts/run_all.py'))
    script = tmp_path/'child.py'
    script.write_text('import argparse\nargparse.ArgumentParser().parse_args()\n')
    monkeypatch.setattr(sys, 'argv', ['run_all.py','--phase','4'])
    module['run_script'](script)
    assert sys.argv == ['run_all.py','--phase','4']


def runner_checker(tmp_path, monkeypatch, *, likelihood_status='PASS',
                   behavior_status='PASS', behavior_protocol='original_behavior_sr_td'):
    module = runpy.run_path(str(ROOT/'scripts/run_all.py'))
    check = module['check_prerequisites']
    monkeypatch.setitem(check.__globals__, 'ROOT', tmp_path)
    gates = {
        'phase_01_data': {'status': 'PASS'},
        'phase_02_epl': {'status': 'PASS'},
        'phase_03_replication': {name: {'status': likelihood_status} for name in ('SR', 'MB', 'MF')},
        'phase_03_5_behavior_replication': {'status': behavior_status, 'baseline_protocol': behavior_protocol},
        'phase_04_5_inverse_temperature': {'status': 'PARTIAL'},
    }
    for phase, value in gates.items():
        folder = tmp_path/phase/'results'
        folder.mkdir(parents=True)
        (folder/'validation.json').write_text(json.dumps(value))
    return check


def test_behavior_replication_requires_likelihood_validation(tmp_path, monkeypatch):
    check = runner_checker(tmp_path, monkeypatch, likelihood_status='FAIL')
    with pytest.raises(RuntimeError, match='All likelihood models must pass'):
        check('3.5')


@pytest.mark.parametrize('status,protocol', [
    ('FAIL', 'original_behavior_sr_td'),
    ('PARTIAL', 'original_behavior_sr_td'),
    ('PASS', 'likelihood_softmax_td0'),
])
def test_runner_blocks_decay_without_original_behavior_replication(tmp_path, monkeypatch, status, protocol):
    check = runner_checker(tmp_path, monkeypatch, behavior_status=status, behavior_protocol=protocol)
    with pytest.raises(RuntimeError, match='Phase 3.5 original behavior replication must pass'):
        check('5')


def test_recovery_can_run_independently_of_behavior_replication(tmp_path, monkeypatch):
    check = runner_checker(tmp_path, monkeypatch, behavior_status='PARTIAL')
    assert check(4) is None
    assert check('4.5') is None


def test_free_beta_requires_likelihood_validation(tmp_path, monkeypatch):
    check = runner_checker(tmp_path, monkeypatch, likelihood_status='FAIL')
    with pytest.raises(RuntimeError, match='All likelihood models must pass'):
        check('4.5')


def test_behavior_pass_cannot_bypass_memory_protocol_gate(tmp_path, monkeypatch):
    check = runner_checker(tmp_path, monkeypatch)
    monkeypatch.setitem(check.__globals__, 'record_memory_gate', lambda: {
        'allowed_to_run': False, 'reason': 'Legacy softmax protocol is blocked.'})
    with pytest.raises(SystemExit, match='Legacy softmax protocol is blocked'):
        check(5)


@pytest.mark.parametrize('arguments,expected', [
    ([], ['1', '2', '3', '3.5', '4', '4.5', '5', '6']),
    (['--phase', '3.5'], ['3.5']),
    (['--phase', '4'], ['4']),
    (['--phase', '4.5'], ['4.5']),
    (['--phase', '6'], ['6']),
])
def test_phase_cli_order_and_selection(tmp_path, monkeypatch, arguments, expected):
    module = runpy.run_path(str(ROOT/'scripts/run_all.py'))
    main = module['main']
    calls, scripts = [], []
    monkeypatch.setitem(main.__globals__, 'ROOT', tmp_path)
    monkeypatch.setitem(main.__globals__, 'check_prerequisites', lambda phase: calls.append(phase))
    monkeypatch.setitem(main.__globals__, 'run_script', lambda path: scripts.append(path))
    monkeypatch.setitem(main.__globals__, 'read_gate', lambda phase: {'status': 'PASS'})
    monkeypatch.setattr(sys, 'argv', ['run_all.py', *arguments])
    main()
    assert calls == expected
    assert scripts == [tmp_path/'scripts/fetch_original.py', *[
        tmp_path/module['PHASES'][phase]/'src/run.py' for phase in expected]]


def test_failed_behavior_report_is_preserved_without_running_decay(tmp_path, monkeypatch):
    check = runner_checker(tmp_path, monkeypatch, behavior_status='FAIL')
    main = check.__globals__['main']
    recovery = tmp_path/'phase_04_recovery/results'
    recovery.mkdir(parents=True)
    (recovery/'validation.json').write_text(json.dumps({'status': 'FAIL', 'allow_memory_decay': False}))
    scripts = []
    monkeypatch.setitem(main.__globals__, 'run_script', lambda path: scripts.append(path))
    monkeypatch.setattr(sys, 'argv', ['run_all.py'])
    with pytest.raises(RuntimeError, match='Phase 3.5 original behavior replication must pass'):
        main()
    report = json.loads((tmp_path/'data/processed/execution.json').read_text())
    assert report['phases']['phase_03_5_behavior_replication']['validation']['status'] == 'FAIL'
    assert 'phase_05_memory_decay' not in report['phases']
    assert tmp_path/'phase_05_memory_decay/src/run.py' not in scripts
