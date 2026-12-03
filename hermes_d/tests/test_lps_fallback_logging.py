"""Missing eligible LPS data retains regional SEIE and uses nonfatal diagnostics."""
from hermes_d.tests.test_seie_lps_eligibility import run_eligibility_case  # noqa: F401


def test_supplied_lps_file_without_matching_pair_retains_regional_emissions(run_eligibility_case):
    """
    Preserve the full enabled SEIE budget when the supplied LPS file has no match.

    Parameters
    ----------
    run_eligibility_case : callable
        Existing real-method SEIE/LPS selection and grid-allocation fixture.
    """
    _, selected, reconciled, points, output = run_eligibility_case(
        enabled=True, available=True, missing_pair=True)
    assert selected.empty
    assert points.empty
    assert reconciled.loc[('030310', 'ES51'), ['nox', 'co2']].tolist() == [1., 100.]
    assert output['nox']['data'].ravel().tolist() == [0., 3.]
    assert output['co2']['data'].ravel().tolist() == [0., 300.]
    calls = run_eligibility_case.log_message.call_args_list
    assert not any(call.kwargs.get('level') == 9 for call in calls)
    warnings = [call.args[0] for call in calls if call.kwargs.get('level') == 7]
    assert not any('No point source found' in message for message in warnings)
