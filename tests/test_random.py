"""numpy.random: the same numbers as NumPy, as numers.Array."""

import pickle

import numpy
import pytest

import numers


def test_generators_give_our_arrays():
    for rng, theirs in [(numers.random.default_rng(5), numpy.random.default_rng(5)),
                        (numers.random.RandomState(5), numpy.random.RandomState(5))]:
        a, b = rng.uniform(0, 1, (3, 4)), theirs.uniform(0, 1, (3, 4))
        assert type(a) is numers.Array and numpy.array_equal(a, b)
        assert type(rng.uniform()) is float  # scalars stay scalars
    rng = numers.random.default_rng(1)
    assert isinstance(rng, numpy.random.Generator) and numers.random.default_rng(rng) is rng
    plain = numpy.random.default_rng(2)
    assert numers.random.default_rng(plain).bit_generator is plain.bit_generator
    assert type(numers.random.rand(2)) is numers.Array and numers.random.Generator is not numpy.random.Generator


def test_others_take_them():
    stats = pytest.importorskip("scipy.stats")
    assert stats.norm.rvs(size=3, random_state=numers.random.default_rng(0)).shape == (3,)
    assert numpy.array_equal(pickle.loads(pickle.dumps(numers.random.default_rng(3))).random(2), numpy.random.default_rng(3).random(2))
