//! The parts of `numpy.random.Generator` that move the elements of a [`DynArray`]: `shuffle`,
//! `permuted`, and the picks of `choice` and `permutation` (with [`crate::index_dyn::take`]).
//!
//! The draws are those of `Generator::rng`, in the order NumPy makes them.

use crate::error::{Error, Result};
pub use crate::kernels::random::BitBuffer;
use crate::kernels::random::Generator;
use crate::kernels::shape::copy_strided_to;
use crate::ufunc::alloc_k_order;
use crate::{DynArray, Order};

/// The elements of `a` in row-major order, copied, after `f` has moved their bytes around.
fn moved(a: &DynArray, f: impl FnOnce(&mut [u8])) -> DynArray {
    let copy = a.copy(Order::C);
    let len = copy.len() * a.dtype().size();
    // SAFETY: `copy` is new, contiguous and seen by nobody else while `f` runs.
    f(unsafe { std::slice::from_raw_parts_mut(copy.as_ptr(), len) });
    copy
}

/// Writes the row-major bytes of `src` (contiguous) into `dst`, of the same shape and type.
fn put(dst: &DynArray, src: &DynArray) -> Result<()> {
    if !dst.is_writeable() || dst.shape() != src.shape() || dst.dtype() != src.dtype() {
        return Err(Error::InvalidValue);
    }
    let size = dst.dtype().size().max(1) as isize;
    let n = dst.ndim();
    let ss = crate::contiguous_strides(src.shape(), 1, Order::C)?;
    let ds: Vec<isize> = dst.strides().iter().map(|s| s / size).collect();
    let ss = ss[..n].to_vec();
    // SAFETY: both checked when made; `src` is a private copy, so they do not overlap.
    unsafe {
        copy_strided_to(
            dst.shape(),
            (src.as_ptr().cast_const(), &ss),
            (dst.as_ptr(), &ds),
            size as usize,
        )
    };
    Ok(())
}

fn swap(buf: &mut [u8], a: usize, b: usize, len: usize) {
    let (lo, hi) = (a.min(b), a.max(b));
    let (left, right) = buf.split_at_mut(hi);
    left[lo..lo + len].swap_with_slice(&mut right[..len]);
}

/// Fisher-Yates over `len` chunks of `chunk` bytes, `step` bytes apart, from `base`.
fn shuffle_chunks(
    g: &mut Generator,
    buf: &mut [u8],
    base: usize,
    len: usize,
    step: usize,
    chunk: usize,
) {
    for i in (1..len).rev() {
        let j = g.rng.bounded_u64(i as u64) as usize;
        if i != j {
            swap(buf, base + i * step, base + j * step, chunk);
        }
    }
}

/// `Generator.shuffle(a, axis)`: the sub-arrays along `axis` in a random order, in place.
pub fn shuffle(g: &mut Generator, a: &DynArray, axis: usize) -> Result<()> {
    if axis >= a.ndim() {
        return Err(Error::AxisOutOfRange {
            axis,
            ndim: a.ndim(),
        });
    }
    if !a.is_writeable() {
        return Err(Error::InvalidValue);
    }
    if a.is_empty() {
        return Ok(());
    }
    // The axis first, as NumPy's swapaxes(x, 0, axis): then each sub-array is one run of bytes.
    let mut perm: Vec<usize> = (0..a.ndim()).collect();
    perm.remove(axis);
    perm.insert(0, axis);
    let front = a.permute(&perm)?;
    let n = front.shape()[0];
    let row = a.len() / n * a.dtype().size();
    let copy = moved(&front, |buf| shuffle_chunks(g, buf, 0, n, row, row));
    put(&front, &copy)
}

/// `Generator.permuted(a, axis, out)`: each lane along `axis` shuffled on its own (the
/// flattened array for `None`), into `out` if given.
pub fn permuted(
    g: &mut Generator,
    a: &DynArray,
    axis: Option<usize>,
    out: Option<&DynArray>,
) -> Result<DynArray> {
    if axis.is_some_and(|ax| ax >= a.ndim()) || a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let out = match out {
        Some(o) if o.dtype() == a.dtype() && o.shape() == a.shape() && o.is_writeable() => {
            o.clone()
        }
        Some(_) => return Err(Error::InvalidValue),
        None => alloc_k_order(a.dtype(), a.shape(), &[a.strides()])?,
    };
    if a.is_empty() {
        return Ok(out);
    }
    let size = a.dtype().size();
    let copy = moved(a, |buf| match axis {
        None => shuffle_chunks(g, buf, 0, a.len(), size, size),
        Some(ax) => {
            let shape = a.shape();
            let outer: usize = shape[..ax].iter().product();
            let (len, inner): (usize, usize) = (shape[ax], shape[ax + 1..].iter().product());
            for o in 0..outer {
                for i in 0..inner {
                    let base = (o * len * inner + i) * size;
                    shuffle_chunks(g, buf, base, len, inner * size, size);
                }
            }
        }
    });
    put(&out, &copy)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> DynArray {
        DynArray::from_vec((0..12i64).collect::<Vec<_>>(), &[3, 4]).unwrap()
    }

    fn sorted(mut v: Vec<i64>) -> Vec<i64> {
        v.sort_unstable();
        v
    }

    #[test]
    fn shuffles_keep_sub_arrays() {
        let mut g = Generator::from_u64(7);
        let a = grid();
        shuffle(&mut g, &a, 1).unwrap(); // whole columns move
        let v = a.to_vec::<i64>().unwrap();
        for r in 0..3 {
            let first = v[r * 4..r * 4 + 4].to_vec();
            assert_eq!(
                first.iter().map(|x| x - r as i64 * 4).collect::<Vec<_>>(),
                v[..4]
            );
        }
        assert_eq!(sorted(v[..4].to_vec()), [0, 1, 2, 3]);
        let b = grid();
        shuffle(&mut g, &b, 0).unwrap();
        let rows = b.to_vec::<i64>().unwrap();
        assert!(rows.chunks(4).all(|c| c[1] == c[0] + 1 && c[3] == c[0] + 3));
        let mut ro = grid();
        ro.set_read_only();
        assert!(shuffle(&mut g, &ro, 0).is_err());
    }

    #[test]
    fn small_integers_as_numpy() {
        use crate::kernels::random::{Pcg64, SeedSequence};
        let seeded = || {
            let ss = SeedSequence::from_words(Some(vec![5]), Vec::new(), 4);
            Generator::from_pcg64(Pcg64::from_seed_sequence(ss))
        };
        let draw = |rng: u32, bits: u32, n: usize| {
            let (mut g, mut buf) = (seeded(), BitBuffer::default());
            (0..n)
                .map(|_| g.rng.buffered_bounded(rng, bits, &mut buf))
                .collect::<Vec<_>>()
        };
        // numpy.random.default_rng(5).integers(0, 9, 6, dtype=numpy.uint8) and the like
        assert_eq!(draw(8, 8, 6), [5, 8, 6, 8, 0, 7]);
        assert_eq!(draw(255, 8, 5), [168, 229, 184, 171, 238]);
        let i16s: Vec<i64> = draw(1002, 16, 5).iter().map(|&v| v as i64 - 3).collect();
        assert_eq!(i16s, [896, 669, 670, 804, 600]);
        let (mut g, mut buf) = (seeded(), BitBuffer::default());
        let bools: Vec<u8> = (0..12)
            .map(|_| u8::from(g.rng.buffered_bool(&mut buf)))
            .collect();
        assert_eq!(bools, [0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0]);
    }

    #[test]
    fn permuted_lanes() {
        let mut g = Generator::from_u64(3);
        let a = grid();
        let p = permuted(&mut g, &a, Some(1), None).unwrap();
        let v = p.to_vec::<i64>().unwrap();
        for r in 0..3 {
            let want: Vec<i64> = (r * 4..r * 4 + 4).collect();
            assert_eq!(sorted(v[r as usize * 4..r as usize * 4 + 4].to_vec()), want);
        }
        let flat = permuted(&mut g, &a, None, None).unwrap();
        assert_eq!(
            sorted(flat.to_vec::<i64>().unwrap()),
            (0..12).collect::<Vec<_>>()
        );
        permuted(&mut g, &a, Some(0), Some(&a)).unwrap(); // in place
        assert_eq!(
            sorted(a.to_vec::<i64>().unwrap()),
            (0..12).collect::<Vec<_>>()
        );
    }
}
