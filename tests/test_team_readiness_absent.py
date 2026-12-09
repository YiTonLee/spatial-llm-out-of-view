"""2026-12-09: a domain the release descriptor does not list (D1 in team-v1.1: no production tool backend) is recorded
by the runner as readiness {} (tools/team_run.py), while the eligibility check read None from the descriptor, so a
correct D1 production run was marked 'readiness differs from the release descriptor'. Absent and empty must agree;
a real difference must still be caught."""
from agent.team import submission


def test_absent_domain_equals_empty_readiness():
    desc = {'readiness': {'d3': {'deplot': {'note_forced_tool': 'production'}}}}
    assert submission.release_readiness(desc, 'd1') == {}
    assert submission.release_readiness({}, 'd1') == {}
    assert submission.release_readiness(desc, 'd3') == {'deplot': {'note_forced_tool': 'production'}}


def test_readiness_mismatch_still_detected():
    desc = {'readiness': {'d3': {'deplot': {'note_forced_tool': 'production'}}}}
    assert submission.readiness_matches({}, desc, 'd1') is True          # the D1 case: absent == empty
    assert submission.readiness_matches({'deplot': {'note_forced_tool': 'production'}}, desc, 'd3') is True
    assert submission.readiness_matches({}, desc, 'd3') is False          # recorded nothing, release lists a backend
    assert submission.readiness_matches({'x': {}}, desc, 'd1') is False   # recorded a backend the release lacks
