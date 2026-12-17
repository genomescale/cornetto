"""One authoritative copy of each discovery decision in format 2."""
import hashlib
import json

import numpy as np
import pytest

import cornetto as co


X = np.array([[6, 2], [2, 6]])


def _refresh(path, member, obj):
    payload = path / member
    payload.write_text(json.dumps(obj))
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sha256"][member] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_rank_evidence_and_detailed_fits(tmp_path):
    result = co.discover(X, max_rank=2, replicates=2, max_iter=2, detail=True, seed=0)
    path = co.save(result, tmp_path / "analysis")
    evidence = json.loads((path / "diagnostics.json").read_text())
    assert evidence["format"] == 2 and evidence["package"] == "cornetto"
    data = (path / "result.json").read_text()
    assert '"diagnostics"' not in data and '"internal_error"' not in data
    assert (path / "diagnostics.json").read_text().count('"internal_error"') == 4
    restored = co.load(path)
    assert restored.W is restored.ranks[restored.rank - 1].W
    for rank, reference in zip(restored.ranks, result.ranks, strict=True):
        assert rank.supports is restored.diagnostics.ranks[rank.rank - 1].supports
        assert not rank.supports.flags.writeable
        for fit, raw, recorded in zip(rank.fits, reference.fits, rank.replicates, strict=True):
            assert fit.keys() == raw.keys()
            assert fit.last_checked_objective == raw.last_checked_objective
            assert fit.internal_error == recorded.internal_error
            np.testing.assert_array_equal(fit.H, raw.H)
            assert fit.sample_errors is recorded.sample_errors
    assert co.verify(X, discovery=restored).scope == "full"


def test_obsolete_formats_and_mixed_payloads(tmp_path):
    run = co.discover(X, max_rank=1, replicates=1, max_iter=2, seed=42)
    path = co.save(run, tmp_path / "saved")
    evidence = json.loads((path / "diagnostics.json").read_text())
    evidence.pop("format", None)
    old = tmp_path / "old.json"
    old.write_text(json.dumps(evidence))
    with pytest.raises(ValueError):
        co.load_diagnostics(old)
    _refresh(path, "diagnostics.json", dict(evidence, format=2, seed=0))
    with pytest.raises(ValueError):
        co.load(path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["format"] = 1
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported"):
        co.load(path)


def test_missing_and_swapped_matrix_references(tmp_path):
    result = co.discover(X, max_rank=2, replicates=2, max_iter=1, seed=0)
    path = co.save(result, tmp_path / "discovery")
    data = json.loads((path / "result.json").read_text())
    chosen = data["ranks"][result.rank - 1]
    chosen["W"] = chosen["H"]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError):
        co.load(path)
    chosen["W"] = {"$array": "absent"}
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="missing numerical array"):
        co.load(path)


def test_conflicting_discovery_views_fail_before_publication(tmp_path):
    r = co.discover(X, seed=3, max_rank=2, replicates=2, max_iter=2, detail=True)
    first, second = r.ranks
    partial = co.Record({k: v for k, v in first.items() if k != "fits"})
    altered = co.Record(first.fits[0], W=np.zeros_like(first.W, dtype=int))
    for changed in (
        dict(W=r.W[::-1] + 1), dict(H=r.H + 1), dict(components=(False,)),
        dict(ranks=(first,)), dict(ranks=(partial, second)),
        dict(ranks=(co.Record(first, fits=(altered, first.fits[1])), second)),
        dict(fits=(co.Record(r.fits[0], H=r.H+1), r.fits[1])),
    ):
        with pytest.raises(ValueError):
            co.save(co.Record(r, **changed), tmp_path/"bad")
        assert not (tmp_path/"bad").exists()
    path = co.save(r, tmp_path/"good")
    restored = co.load(path)
    for name, array in [("profiles", restored.W), ("exposures", restored.H)]:
        np.testing.assert_array_equal(co.read_matrix(path/f"{name}.tsv").values, array)


def test_detail_must_cover_the_same_ranks_and_replicates(tmp_path):
    r = co.discover(X, max_rank=2, replicates=2, detail=True, seed=0, max_iter=2)
    path = co.save(r, tmp_path / "details")
    text = (path/"result.json").read_text()
    data = json.loads(text)
    del data["ranks"][1]["fits"]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="rank 2.*fits"):
        co.load(path)
    for field, value in [("rank", 1), ("embedding_dimension", 1), ("replicate", 1)]:
        data = json.loads(text)
        data["ranks"][1]["fits"][0][field] = value
        _refresh(path, "result.json", data)
        with pytest.raises(ValueError, match="rank 2"):
            co.load(path)
    data = json.loads(text)
    del data["ranks"][0]["fits"][0]
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="rank 1.*count"):
        co.load(path)


def test_isolated_normalization_and_square_substitution(tmp_path):
    fit = co.fit(X, 2, seed=1, max_iter=3)
    for key, value in [
        ("W", fit.W[::-1]), ("H", -np.ones_like(fit.H)), ("P", fit.P[::-1]),
        ("A", np.full_like(fit.A, np.nan)), ("U", fit.U.astype("float32")),
        ("row_converged", fit.row_steps), ("embedding_dimension", 1),
    ]:
        with pytest.raises(ValueError, match=key):
            co.save(co.Record(fit, **{key: value}), tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
    path = co.save(fit, tmp_path / "isolated")
    data = json.loads((path / "result.json").read_text())
    data["W"], data["H"] = data["H"], data["W"]
    (path / "result.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="altered"):
        co.load(path)
    _refresh(path, "result.json", data)
    with pytest.raises(ValueError, match="W"):
        co.load(path)


def test_standalone_evidence_rejects_impossible_total(tmp_path):
    r = co.discover(X, seed=0, max_rank=1, replicates=1, max_iter=1)
    path = co.save(r, tmp_path / "standalone") / "diagnostics.json"
    data = json.loads(path.read_text())
    data["ranks"][0]["replicates"][0]["total_error"] = 1e120
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="initial pass.*rank 1.*replicate 0.*total"):
        co.load_diagnostics(path)
