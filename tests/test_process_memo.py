"""evalkit.process_memo: slow process_docs results reused within one process."""

from evalkit import process_memo


class FakeDataset(list):
    def __init__(self, items, fingerprint):
        super().__init__(items)
        self._fingerprint = fingerprint


def test_same_dataset_and_version_is_built_once():
    process_memo.clear()
    calls = []

    def build(ds):
        calls.append(1)
        return [x * 2 for x in ds]

    ds = FakeDataset([1, 2], "fp1")
    assert process_memo.memoized(ds, ("v", 1), build) == [2, 4]
    assert process_memo.memoized(FakeDataset([1, 2], "fp1"), ("v", 1), build) == [2, 4]
    assert len(calls) == 1
    process_memo.memoized(ds, ("v", 2), build)                         # other version: rebuilt
    process_memo.memoized(FakeDataset([1, 2], "fp2"), ("v", 1), build)  # other data: rebuilt
    assert len(calls) == 3


def test_no_fingerprint_is_always_rebuilt_and_entries_are_bounded():
    process_memo.clear()
    calls = []
    for _ in range(2):
        process_memo.memoized([1], ("v",), lambda ds: calls.append(1))
    assert len(calls) == 2
    for i in range(process_memo.MAX_ENTRIES + 3):
        process_memo.memoized(FakeDataset([i], f"fp{i}"), ("v",), lambda ds: ds)
    assert len(process_memo._RESULTS) == process_memo.MAX_ENTRIES
