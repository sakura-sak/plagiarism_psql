"""Равные оценки: источником становится самая ранняя работа."""

from types import SimpleNamespace

from cascade import is_junk_chunk, pick_earliest_hit, shared_content_count


def point(document_id: int, score: float):
    return SimpleNamespace(score=score, payload={"document_id": document_id})


def test_ten_identical_copies_pick_the_first_upload():
    copies = [point(document_id, 1.0) for document_id in range(10, 0, -1)]
    chosen = pick_earliest_hit(copies)
    assert chosen.payload["document_id"] == 1


def test_lower_score_does_not_win_on_id():
    points = [point(1, 0.90), point(2, 0.99)]
    chosen = pick_earliest_hit(points)
    assert chosen.payload["document_id"] == 2


def test_junk_chunks_are_dropped():
    assert is_junk_chunk("Adobe Identity D:20261101120000 Registry Ordering")
    assert is_junk_chunk("1 0 0 0 0 12 2026")
    assert is_junk_chunk("короткий текст")
    long = " ".join(["документ"] * 20)
    assert not is_junk_chunk(long)


def test_short_overlap_is_not_enough():
    left = "при наличии и при отсутствии система проверяет документ"
    right = "при наличии и при отсутствии отчёт показывает процент"
    assert shared_content_count(left, right) < 8


if __name__ == "__main__":
    test_ten_identical_copies_pick_the_first_upload()
    test_lower_score_does_not_win_on_id()
    test_junk_chunks_are_dropped()
    test_short_overlap_is_not_enough()
    print("ok")
