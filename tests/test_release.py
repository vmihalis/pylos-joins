import pytest
import verify


def test_published_measurements():
    verify.main()


@pytest.mark.parametrize('fault', ['absent', 'duplicate', 'invalid'])
def test_bad_export(fault):
    rows = verify.read('recovery/revision.json')['scores']
    if fault == 'duplicate':
        rows[1] = rows[0]
    elif fault == 'absent':
        rows.pop()
    else:
        rows[0][5] = float('nan')
    with pytest.raises(ValueError):
        verify.regional(rows, 1156)
