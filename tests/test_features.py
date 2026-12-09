import numpy as np

from voind.config import TrackerParams
from voind.features import detect, make_detector, match_features

from helpers import textured

DET = make_detector(TrackerParams())


def desc(*rows):
    return np.array(rows, dtype=np.uint8)


def flip_bits(d: np.ndarray, n: int) -> np.ndarray:
    out = d.copy()
    bits = np.unpackbits(out)
    bits[:n] ^= 1
    return np.packbits(bits)


A = np.random.default_rng(1).integers(0, 256, 32, dtype=np.uint8)
B = np.random.default_rng(2).integers(0, 256, 32, dtype=np.uint8)


def test_detect_handles_missing_and_blank_frames():
    assert len(detect(DET, None)) == 0
    assert len(detect(DET, np.zeros((0, 0), np.uint8))) == 0
    assert len(detect(DET, np.zeros((360, 640, 3), np.uint8))) == 0  # wrong rank for a grey image
    blank = detect(DET, np.full((360, 640), 128, np.uint8))
    assert len(blank) == 0 and blank.descriptors is None


def test_missing_descriptors_produce_no_matches():
    for ref, cur in [(None, desc(A)), (desc(A, B), None), (None, None)]:
        m = match_features(ref, cur, 0.8, 64)
        assert m.n_filtered == 0 and m.n_candidates == 0


def test_single_reference_descriptor_cannot_pass_ratio_test():
    m = match_features(desc(A), desc(A), 0.8, 64)
    assert m.n_filtered == 0


def test_ambiguous_match_is_rejected_by_ratio_test():
    # The reference holds the same descriptor twice: nearest and second-nearest tie.
    m = match_features(desc(A, A, B), desc(A), 0.8, 64)
    assert m.n_filtered == 0
    assert m.n_rejected_ratio == 1


def test_distance_ceiling_rejects_far_matches():
    far = flip_bits(A, 100)
    m = match_features(desc(A, B), desc(far), 0.8, 64)
    assert m.n_filtered == 0 and m.n_rejected_distance == 1


def test_duplicate_claims_on_one_reference_feature_keep_the_closest():
    cur = desc(flip_bits(A, 3), A)  # both prefer reference A; index 1 is the exact match
    m = match_features(desc(A, B), cur, 0.8, 64)
    assert m.n_filtered == 1
    assert m.n_rejected_duplicate == 1
    assert m.ref_idx.tolist() == [0] and m.cur_idx.tolist() == [1]


def test_real_frames_match_one_to_one():
    a, b = detect(DET, textured(100, 100, seed=1)[:, :, 0]), detect(DET, textured(103, 100, seed=2)[:, :, 0])
    m = match_features(a.descriptors, b.descriptors, 0.8, 64)
    assert m.n_filtered > 200
    assert len(set(m.ref_idx.tolist())) == m.n_filtered
    assert len(set(m.cur_idx.tolist())) == m.n_filtered
