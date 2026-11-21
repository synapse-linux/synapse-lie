# SPDX-License-Identifier: MIT
"""Recover the shared key axis of a single gated-delta update from recorded states."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/"evidence/mini-sqlite-gdn-history-20261121-r1296"
SOURCE_STRONG = "750804016e85380d709a131e01af8ef76e391a4a1a0f67c81e8b7360cf2f448e"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit(previous, following, training_rows):
    """Estimate scalar decay and a unit key direction using only the specified rows."""
    x, y = previous[training_rows], following[training_rows]
    decay = np.vdot(x, y) / np.vdot(x, x)
    for _ in range(160):
        _, _, right = np.linalg.svd(y - decay*x, full_matrices=False)
        key = right[0]
        perpendicular = x - np.outer(x @ key, key)
        projected_y = y - np.outer(y @ key, key)
        next_decay = np.vdot(perpendicular, projected_y) / np.vdot(perpendicular, perpendicular)
        if abs(next_decay - decay) < 1e-12:
            break
        decay = next_decay
    else:
        raise ValueError("unconverged decay estimate")
    require(np.isfinite(decay) and np.isfinite(key).all(), "non-finite fit")
    return decay, key


def fit_head(x, y):
    decay, key = fit(x, y, slice(None,None,2))
    check_decay, check_key = fit(x, y, slice(1,None,2))
    update = y - decay*x
    amplitude = update @ key
    residual = update - np.outer(amplitude,key)
    held_out = np.linalg.norm(residual[1::2])/np.linalg.norm(update[1::2])
    return dict(decay=decay, key=key, amplitude=amplitude, residual=residual,
                held_out=held_out, other_half_decay_error=abs(decay-check_decay),
                other_half_key_alignment=abs(np.vdot(key,check_key)))


def check_grouping(heads, key_heads):
    keys = np.array([h["key"] for h in heads])
    indices = np.arange(len(heads))
    same = (indices[:,None] % key_heads) == (indices[None,:] % key_heads)
    distinct = ~np.eye(len(heads), dtype=bool)
    score = np.abs(keys @ keys.T)
    strongest = np.argsort(-np.where(distinct,score,-1.),axis=1)[:,:len(heads)//key_heads-1]
    recovered = np.all(same[indices[:,None],strongest],axis=1)
    return dict(heads_with_all_expected_nearest_peers=int(recovered.sum()),
                min_cosine_among_expected_peers=float(score[distinct & same].min()),
                max_cosine_among_other_heads=float(score[~same].max()))


def compare_engines(native, reference, key_heads):
    """Identify the reference group with the strongest absolute key alignment."""
    native_keys = np.stack([head["key"] for head in native])
    reference_keys = np.stack([head["key"] for head in reference])
    alignments = np.abs(native_keys @ reference_keys.T)
    # Each physical group has one representative in every consecutive set of key_heads.
    by_group = alignments.reshape(len(native), -1, key_heads).mean(axis=1)
    physical_groups = np.arange(len(native)) % key_heads
    rows = np.arange(len(native))
    expected = by_group[rows, physical_groups]
    competitors = by_group.copy()
    competitors[rows, physical_groups] = -np.inf
    margin = expected - competitors.max(axis=1)
    return dict(heads_with_matching_reference_group=int((margin > 0).sum()),
                min_expected_group_cosine=float(expected.min()),
                min_margin_over_other_groups=float(margin.min()))


def fixture():
    rng = np.random.default_rng(33)
    keys = rng.normal(size=(3,12))
    keys /= np.linalg.norm(keys,axis=1,keepdims=True)
    heads = []
    for h in range(9):
        x = rng.normal(size=(16,12))
        y = (h+1)/10*x + np.outer(rng.normal(size=16),keys[h%3])
        fit_h = fit_head(x,y)
        require(fit_h["held_out"] < 1e-9 and abs(fit_h["decay"] - (h+1)/10) < 1e-9
                and abs(np.vdot(fit_h["key"],keys[h%3])) > 1-1e-11, "synthetic recurrence")
        heads.append(fit_h)
    require(check_grouping(heads,3)["heads_with_all_expected_nearest_peers"]==9,"synthetic grouping")
    reference = heads.copy()
    require(compare_engines(heads, reference, 3)["heads_with_matching_reference_group"] == 9,
            "cross-engine grouping")
    heads[0],heads[1]=heads[1],heads[0]
    require(check_grouping(heads,3)["heads_with_all_expected_nearest_peers"]<9,"swapped-head negative control")
    require(compare_engines(heads, reference, 3)["heads_with_matching_reference_group"] == 7,
            "cross-engine swapped-head negative control")


def main():
    fixture()
    source, = [p for p in SOURCE.glob("collected-*") if (p/"capture").is_dir()]
    require(sha(source/"strong-closure.json")==SOURCE_STRONG,"recorded state closure")
    inventory = json.loads((source/"strong-closure.json").read_bytes())["artifact_hashes"]
    matrices, fits, engines = {}, {}, {}
    for engine in ("lie","reference"):
        data = []
        for moment in ("earlier","terminal"):
            relative=f"capture/{engine}-{moment}/gdn46-state.f32"
            path=source/relative
            require(sha(path)==inventory[relative],"state hash")
            state=np.fromfile(path,dtype="<f4").astype(np.float64).reshape(48,128,128)
            require(np.isfinite(state).all(),"finite state")
            data.append(state)
        matrices[engine]=data
        heads=[fit_head(x,y) for x,y in zip(*data,strict=True)]
        fits[engine]=heads
        engines[engine]=dict(**check_grouping(heads,16),
                    max_held_out_relative_update_residual=max(h["held_out"] for h in heads),
                    max_decay_difference_between_fit_halves=max(h["other_half_decay_error"] for h in heads),
                    min_key_alignment_between_fit_halves=min(h["other_half_key_alignment"] for h in heads))
        require(engines[engine]["max_held_out_relative_update_residual"] < 0.001 and
                engines[engine]["min_key_alignment_between_fit_halves"] > 0.9999,
                "held-out rows do not support the fitted key and decay")
    grouping = compare_engines(fits["lie"], fits["reference"], 16)
    old_l,new_l=matrices["lie"]
    old_r,new_r=matrices["reference"]
    denominator=np.sum((new_l-new_r)**2)
    projections={}
    for i,(a,b) in enumerate(zip(fits["lie"],fits["reference"],strict=True)):
        if np.vdot(a["key"],b["key"])<0:
            b["key"]=-b["key"]
            b["amplitude"]=-b["amplitude"]
        terms = {
            "incoming_state":(a["decay"]+b["decay"])/2 * (old_l[i]-old_r[i]),
            "decay_difference":(a["decay"]-b["decay"])/2 * (old_l[i]+old_r[i]),
            "key_direction":np.outer((a["amplitude"]+b["amplitude"])/2, a["key"]-b["key"]),
            "value_update_amplitude":np.outer(a["amplitude"]-b["amplitude"],(a["key"]+b["key"])/2),
            "fit_residual":a["residual"]-b["residual"],
        }
        total=new_l[i]-new_r[i]
        require(np.allclose(sum(terms.values()),total,atol=1e-13,rtol=1e-12),"matrix decomposition")
        for name,term in terms.items():
            projections[name]=projections.get(name,0.)+np.vdot(total,term)/denominator
    require(abs(sum(projections.values())-1)<1e-12,"projection sum")
    return dict(block=46,position_zero_based=5367,shape=[48,128,128],original_task="sqlite-with-gcov",
                source_strong_sha256=SOURCE_STRONG,engines=engines,
                native_to_reference_grouping=grouping,
                signed_fraction_of_post_state_difference=projections,
                method="Fit next state = decay * prior state + outer(value update, unit key) on even matrix rows. Validate the key axis on odd rows and independently fit on odd rows. Use absolute key cosines for within-engine grouping. For decomposition align key signs between engines, split products symmetrically and project each term onto the observed state difference.",
                limit="This compares two original-weight state transitions on one recorded token with different incoming states. The fractions refer to the recurrent state after that token. They do not measure the model's end-turn probability or identify the first source of history drift.")


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
