import pytest

from ers.models import Incident
from ers.state import IncidentRecord, IncidentState, Option

INCIDENT = Incident("I1", "B", "High", 1, frozenset({"X"}), 0.0, 5.0, 100.0)
OPTION = Option.single("R1", 0.0, 10.0, ("A", "B"), 0.3)


def test_new_record_is_pending():
    # What: a revealed incident starts as PENDING. Why: NOT_YET_KNOWN incidents have no record at all.
    assert IncidentRecord(INCIDENT).state is IncidentState.PENDING


def test_legal_moves():
    # What: the moves of the lifecycle table. Why: these are exactly the transitions the event loop uses.
    # By hand: PENDING to ASSIGNED_NOT_STARTED to ASSIGNED_NOT_STARTED (changed) to PENDING (waits again) to STARTED.
    record = IncidentRecord(INCIDENT)
    record.mark_provisional(OPTION)
    record.mark_provisional(OPTION)
    record.mark_pending()
    assert record.option is None
    record.mark_started(OPTION)
    assert record.state is IncidentState.STARTED and record.option == OPTION


def test_final_states_cannot_change():
    # What: STARTED and UNHANDLED are terminal. Why: a started responder has left; an unhandled incident stays so.
    started = IncidentRecord(INCIDENT)
    started.mark_started(OPTION)
    with pytest.raises(ValueError):
        started.mark_pending()
    unhandled = IncidentRecord(INCIDENT)
    unhandled.mark_unhandled(12.0, "DEADLINE")
    assert (unhandled.unhandled_at, unhandled.unhandled_reason) == (12.0, "DEADLINE")
    with pytest.raises(ValueError):
        unhandled.mark_started(OPTION)

