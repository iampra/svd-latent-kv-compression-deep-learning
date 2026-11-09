import pytest
from research.reuse_qwen_reference import validate_reference_reuse


def test_rank_grid_only_can_reuse_unchanged_native_reference():
    old={"output":"old","rank_fractions":[.125,.25,.5,1.],"sequence_length":1024,"revision":"pinned"}
    new=dict(old,output="new",rank_fractions=[.25,.5,.75,1.])
    validate_reference_reuse(old,new)
    with pytest.raises(ValueError,match="inputs changed"):
        validate_reference_reuse(old,dict(new,sequence_length=128))
    with pytest.raises(ValueError,match="same configuration fields"):
        validate_reference_reuse(old,dict(new,dtype="float16"))
    with pytest.raises(ValueError,match="separate output"):
        validate_reference_reuse(old,dict(new,output="old"))
