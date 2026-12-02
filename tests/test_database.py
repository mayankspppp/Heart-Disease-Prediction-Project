from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from src.database import (
    Assessment,
    count_assessments,
    delete_assessment,
    fetch_assessments,
    init_database,
    purge_expired_assessments,
    save_assessment,
)


def test_database_round_trip(tmp_path):
    url = f"sqlite:///{tmp_path/'test.db'}"
    init_database(url)
    assessment_id = save_assessment(
        {"age": 55}, 0.42, 1, "Test Model", "1.0", True, url
    )
    rows = fetch_assessments(database_url=url)
    assert rows[0]["id"] == assessment_id
    assert count_assessments(url) == 1
    assert delete_assessment(assessment_id, url)
    assert count_assessments(url) == 0


def test_purge_expired_assessments_respects_retention_window(tmp_path):
    url = f"sqlite:///{tmp_path/'retention.db'}"
    assessment_id = save_assessment(
        {"age": 55}, 0.42, 1, "Test Model", "1.0", False, url
    )
    engine = init_database(url)
    with Session(engine) as session:
        assessment = session.get(Assessment, assessment_id)
        assessment.created_at = datetime.now(timezone.utc) - timedelta(days=31)
        session.commit()

    assert purge_expired_assessments(0, url) == 0
    assert purge_expired_assessments(30, url) == 1
    assert count_assessments(url) == 0
