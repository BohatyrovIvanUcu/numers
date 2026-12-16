//! NumPy's differences, integrals, interpolation, statistics, histograms, sort keys and set
//! functions on [`DynArray`]s: `diff`, `ediff1d`, `gradient`, `trapezoid`, `convolve`, `correlate`,
//! `interp`, `cov`, `corrcoef`, `digitize`, `histogram_bin_edges`, `histogramdd` (so `histogram2d`),
//! `lexsort`, `isin`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d` and the `unique_*` family.
//!
//! Each errors where NumPy raises, warns or has rules numers does not follow; then the caller asks
//! NumPy.
//!
//! ```
//! use numers::DynArray;
//! use numers::extra_dyn::diff;
//!
//! let a = DynArray::from_vec(vec![1i32, 4, 9], &[3])?;
//! assert_eq!(diff(&a, 1, 0, None, None)?.to_vec::<i32>(), Some(vec![3, 5]));
//! # Ok::<(), numers::Error>(())
//! ```

use crate::DynArray;
use crate::create_dyn::scalar;
use crate::dtype::{Casting, can_cast, promote_types};
use crate::dtype::{DType, Item};
use crate::error::{Error, Result};
use crate::index_dyn::{POSITION, pos_vec_to_dyn};
use crate::kernels::element::{Float, Number, RawBool, Reduce};
use crate::kernels::extra::{
    ConvolveMode, GradientSpacing, HistBins, convolve_raw, correlate_len, correlate_raw, diff_rows,
    digitize_raw, ediff1d_raw, gradient_rows, histogram_bin_edges_checked,
    histogramdd as histogramdd_raw, interp_raw, intersect1d_raw, isin_raw, lexsort_rows,
    prepare_periodic_interp, setdiff1d_raw, setxor1d_raw, trapezoid_rows, union1d_raw,
};
use crate::kernels::sort::distinct_all;
use crate::kernels::typed::{Array, View};
use crate::kernels::walk::{broadcast_shape, broadcast_strides};
use crate::layout::MAX_NDIM;
use crate::layout::{Order, contiguous_strides};
use crate::shape_dyn::ravel;
use crate::sort_dyn::{UniqueDyn, unique as unique_raw};
use crate::ufunc::{Arg, Ufunc, alloc_k_order, assign};

macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            _ => with_number!($dtype, $t => $body),
        }
    };
}

macro_rules! with_number {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            _ => with_float!($dtype, $t => $body),
        }
    };
}

macro_rules! with_float {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => return Err(Error::InvalidValue),
        }
    };
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

/// The float type NumPy computes these in for `d`: float32 stays, all else is float64.
fn float_for(d: DType) -> DType {
    if d == DType::F32 { d } else { DType::F64 }
}

/// `a`'s first element and its element strides, as `T`.
fn raw<T>(a: &DynArray) -> (*const T, [isize; MAX_NDIM]) {
    (a.as_ptr().cast_const().cast(), a.element_strides_buf())
}

/// `arg` as an array of `dtype`: an array cast, a Python number given the type as NumPy does.
fn settled(arg: Arg, dtype: DType) -> Result<DynArray> {
    match arg {
        Arg::Array(a) => a.astype(dtype),
        number => scalar(number, dtype),
    }
}

/// The elements of `a` in row-major order, as `T`.
fn elements<T: Item>(a: &DynArray, dtype: DType) -> Result<Vec<T>> {
    a.astype(dtype)?.to_vec().ok_or(Error::InvalidValue)
}

/// The elements of `a` as `f64`s, in row-major order.
pub fn f64s(a: &DynArray) -> Result<Vec<f64>> {
    elements(a, DType::F64)
}

/// `a` as an `Array<T>` of floats, through `f64`.
fn to_array<T: Float>(a: &DynArray) -> Result<Array<T>> {
    Array::from_vec(f64s(a)?.into_iter().map(T::from_f64).collect(), a.shape())
}

fn from_array<T: Item>(a: &Array<T>) -> Result<DynArray> {
    DynArray::from_vec(a.as_slice().to_vec(), a.shape())
}

fn any_nan(a: &DynArray) -> Result<bool> {
    Ok(match a.dtype() {
        DType::F32 => elements::<f32>(a, DType::F32)?.iter().any(|x| x.is_nan()),
        DType::F64 => f64s(a)?.iter().any(|x| x.is_nan()),
        _ => false,
    })
}

/// The `n`-th difference of `a` along `axis` into `out`, of `a`'s type; xor for bools.
fn diff_into(a: &DynArray, n: usize, axis: usize, out: &DynArray) -> Result<()> {
    let nd = a.ndim();
    let so = out.element_strides();
    let o = (out.as_ptr(), &so[..nd]);
    if a.dtype() == DType::Bool {
        let (p, s) = raw::<RawBool>(a);
        // SAFETY: `a` holds bools, `out` is new, of them, and of the shape `diff_rows` writes.
        unsafe {
            diff_rows::<RawBool>(
                a.shape(),
                axis,
                n,
                (p, &s[..nd]),
                (o.0.cast(), o.1),
                |x, y| RawBool::from(bool::from(x) ^ bool::from(y)),
            )
        };
        return Ok(());
    }
    with_number!(a.dtype(), T => {
        let (p, s) = raw::<T>(a);
        // SAFETY: as above, of `T`.
        unsafe { diff_rows::<T>(a.shape(), axis, n, (p, &s[..nd]), (o.0.cast(), o.1), T::subtract) };
    });
    Ok(())
}

/// `numpy.diff(a, n, axis, prepend, append)` for `n > 0`. `prepend` and `append` are 0-d (repeated
/// along `axis`) or of `a`'s shape but for `axis`; the result then has the type of all three.
pub fn diff(
    a: &DynArray,
    n: usize,
    axis: usize,
    prepend: Option<&DynArray>,
    append: Option<&DynArray>,
) -> Result<DynArray> {
    let nd = a.ndim();
    if axis >= nd || n == 0 {
        return Err(Error::InvalidValue);
    }
    if prepend.is_none() && append.is_none() {
        let mut shape = a.shape().to_vec();
        shape[axis] = shape[axis].saturating_sub(n);
        let out = alloc_k_order(a.dtype(), &shape, &[&a.element_strides()[..nd]])?;
        diff_into(a, n, axis, &out)?;
        return Ok(out);
    }
    let mut dtype = a.dtype();
    for p in prepend.iter().chain(append.iter()) {
        dtype = promote_types(dtype, p.dtype())?;
    }
    let len = |p: &DynArray| {
        if p.ndim() == 0 {
            Ok(1)
        } else if p.ndim() == nd && (0..nd).all(|i| i == axis || p.shape()[i] == a.shape()[i]) {
            Ok(p.shape()[axis])
        } else {
            Err(Error::ShapeMismatch)
        }
    };
    let parts = [prepend, Some(a), append];
    let mut shape = a.shape().to_vec();
    shape[axis] = 0;
    for p in parts.iter().flatten() {
        shape[axis] += len(p)?;
    }
    let all = DynArray::zeros(dtype, &shape, Order::C)?;
    let mut at = 0;
    for p in parts.into_iter().flatten() {
        let k = len(p)?;
        let dst = all.slice(axis, at, 1, k)?;
        if p.ndim() == 0 {
            assign(&dst, &p.view(0, dst.shape(), &[0; MAX_NDIM][..nd])?)?;
        } else {
            assign(&dst, p)?;
        }
        at += k;
    }
    shape[axis] = shape[axis].saturating_sub(n);
    let out = DynArray::zeros(dtype, &shape, Order::C)?;
    diff_into(&all, n, axis, &out)?;
    Ok(out)
}

/// `numpy.ediff1d(a, to_end, to_begin)`: the differences of the flattened `a`, with the others
/// cast to `a`'s type around them; an error for bools and where that cast is not `same_kind`.
pub fn ediff1d(
    a: &DynArray,
    to_end: Option<&DynArray>,
    to_begin: Option<&DynArray>,
) -> Result<DynArray> {
    let dtype = a.dtype();
    let flat = ravel(a, Order::C)?;
    let n = flat.len();
    with_number!(dtype, T => {
        let part = |p: Option<&DynArray>| match p {
            None => Ok(Vec::new()),
            Some(p) if can_cast(p.dtype(), dtype, Casting::SameKind) => elements::<T>(p, dtype),
            Some(_) => Err(Error::InvalidValue),
        };
        let (begin, end) = (part(to_begin)?, part(to_end)?);
        let total = begin.len() + n.saturating_sub(1) + end.len();
        let out = DynArray::zeros(dtype, &[total], Order::C)?;
        let (p, s) = raw::<T>(&flat);
        // SAFETY: `flat` holds `n` `T`s at its stride; `out` is new and holds `total`.
        unsafe { ediff1d_raw::<T>(n, (p, s[0]), &begin, &end, out.as_ptr().cast()) };
        Ok(out)
    })
}

/// The spacing of one axis for [`gradient`].
#[derive(Clone, Debug)]
pub enum Spacing {
    /// The same step everywhere.
    Uniform(f64),
    /// The coordinate of each point.
    Coords(Vec<f64>),
}

/// `numpy.gradient(f, *spacing, axis=axes, edge_order)`: one array per axis in `axes`, in float32
/// for float32 and float64 otherwise, laid out as `f`.
pub fn gradient(
    f: &DynArray,
    spacing: &[Spacing],
    axes: &[usize],
    edge_order: usize,
) -> Result<Vec<DynArray>> {
    let nd = f.ndim();
    if f.dtype() == DType::Bool
        || !matches!(edge_order, 1 | 2)
        || spacing.len() != axes.len()
        || axes
            .iter()
            .any(|&ax| ax >= nd || f.shape()[ax] <= edge_order)
    {
        return Err(Error::InvalidValue);
    }
    for (&ax, sp) in axes.iter().zip(spacing) {
        if matches!(sp, Spacing::Coords(c) if c.len() != f.shape()[ax]) {
            return Err(Error::ShapeMismatch);
        }
    }
    let dtype = float_for(f.dtype());
    let conv = f.astype(dtype)?;
    let mut out = Vec::with_capacity(axes.len());
    for (&ax, sp) in axes.iter().zip(spacing) {
        let o = alloc_k_order(dtype, f.shape(), &[&f.element_strides()[..nd]])?;
        let so = o.element_strides();
        with_float!(dtype, T => {
            let coords: Vec<T>;
            let gs = match sp {
                Spacing::Uniform(dx) => GradientSpacing::Uniform(T::from_f64(*dx)),
                Spacing::Coords(c) => {
                    coords = c.iter().map(|&v| T::from_f64(v)).collect();
                    GradientSpacing::Coords(&coords)
                }
            };
            let (p, s) = raw::<T>(&conv);
            // SAFETY: `conv` holds `T`s; `o` is new and of its shape.
            unsafe {
                gradient_rows::<T>(f.shape(), ax, gs, edge_order, (p, &s[..nd]), (o.as_ptr().cast(), &so[..nd]))?
            };
        });
        out.push(o);
    }
    Ok(out)
}

/// `numpy.trapezoid(y, x, dx, axis)`. `x` is 1-D along `axis` or broadcasts to `y`. The result is
/// float32 if `y`, `x` and a typed `dx` are, else float64; 0-d where `y` is 1-D.
pub fn trapezoid(y: &DynArray, x: Option<&DynArray>, dx: Arg, axis: usize) -> Result<DynArray> {
    let nd = y.ndim();
    if axis >= nd || y.dtype() == DType::Bool || x.is_some_and(|x| x.dtype() == DType::Bool) {
        return Err(Error::InvalidValue);
    }
    if matches!(dx, Arg::Array(d) if d.ndim() != 0) {
        return Err(Error::ShapeMismatch);
    }
    let dx_wide = matches!(dx, Arg::Array(d) if d.dtype() != DType::F32);
    let dx = f64s(&settled(dx, DType::F64)?)?[0];
    let dtype = if y.dtype() == DType::F32 && !dx_wide && x.is_none_or(|x| x.dtype() == DType::F32)
    {
        DType::F32
    } else {
        DType::F64
    };
    let shape = y.shape();
    let x = match x {
        None => None,
        Some(x) => {
            let conv = x.astype(dtype)?;
            let s = conv.element_strides();
            let strides = if x.ndim() == 1 {
                if x.len() != shape[axis] {
                    return Err(Error::ShapeMismatch);
                }
                let mut st = [0; MAX_NDIM];
                st[axis] = s[0];
                st
            } else {
                let (b, bn) = broadcast_shape(shape, x.shape())?;
                if &b[..bn] != shape {
                    return Err(Error::ShapeMismatch);
                }
                broadcast_strides(x.shape(), &s[..x.ndim()], shape)?
            };
            Some((conv, strides))
        }
    };
    let conv = y.astype(dtype)?;
    let out_shape: Vec<usize> = (0..nd).filter(|&i| i != axis).map(|i| shape[i]).collect();
    let out = DynArray::zeros(dtype, &out_shape, Order::C)?;
    let so = out.element_strides();
    let mut os = [0; MAX_NDIM];
    for (k, i) in (0..nd).filter(|&i| i != axis).enumerate() {
        os[i] = so[k];
    }
    with_float!(dtype, T => {
        let (p, s) = raw::<T>(&conv);
        let xs = x.as_ref().map(|(c, st)| (raw::<T>(c).0, &st[..nd]));
        // SAFETY: `conv` and `x` hold `T`s over `shape`; `out` is new, `os` skips `axis`.
        unsafe {
            trapezoid_rows::<T>(shape, axis, (p, &s[..nd]), xs, T::from_f64(dx), (out.as_ptr().cast(), &os[..nd]))
        };
    });
    Ok(out)
}

fn conv_corr(a: Arg, v: Arg, mode: ConvolveMode, convolve: bool) -> Result<DynArray> {
    let len = |x: &Arg| match x {
        Arg::Array(a) if a.ndim() > 1 => Err(Error::InvalidValue),
        Arg::Array(a) if a.ndim() == 1 => Ok(a.len()),
        _ => Ok(1),
    };
    let (n, m) = (len(&a)?, len(&v)?);
    if n == 0 || m == 0 {
        return Err(Error::InvalidValue);
    }
    let (dtype, _) = Ufunc::Multiply.types(&[a, v]).ok_or(Error::InvalidValue)?;
    let a = ravel(&settled(a, dtype)?, Order::C)?;
    let v = ravel(&settled(v, dtype)?, Order::C)?;
    let out = DynArray::zeros(dtype, &[correlate_len(n, m, mode)], Order::C)?;
    with_real!(dtype, T => {
        let ((pa, sa), (pv, sv)) = (raw::<T>(&a), raw::<T>(&v));
        let (a, v, o) = ((pa, n, sa[0]), (pv, m, sv[0]), out.as_ptr().cast());
        // SAFETY: `a` and `v` hold `n` and `m` `T`s at their strides; `out` is new and as long as
        // the mode makes it.
        unsafe {
            if convolve {
                convolve_raw::<T>(a, v, mode, o)
            } else {
                correlate_raw::<T>(a, v, mode, o)
            }
        };
    });
    Ok(out)
}

/// `numpy.convolve(a, v, mode)` of two 1-D arrays or numbers, in their common type.
pub fn convolve(a: Arg, v: Arg, mode: ConvolveMode) -> Result<DynArray> {
    conv_corr(a, v, mode, true)
}

/// `numpy.correlate(a, v, mode)` of two 1-D arrays or numbers, in their common type.
pub fn correlate(a: Arg, v: Arg, mode: ConvolveMode) -> Result<DynArray> {
    conv_corr(a, v, mode, false)
}

/// `numpy.interp(x, xp, fp, left, right, period)`, in float64 and of `x`'s shape.
pub fn interp(
    x: Arg,
    xp: &[f64],
    fp: &[f64],
    left: Option<f64>,
    right: Option<f64>,
    period: Option<f64>,
) -> Result<DynArray> {
    if xp.is_empty() || xp.len() != fp.len() || period.is_some_and(|p| p == 0.0 || !p.is_finite()) {
        return Err(Error::InvalidValue);
    }
    let mut x = settled(x, DType::F64)?;
    let (xp, fp, left, right) = match period {
        Some(p) => {
            let (xp, fp) = prepare_periodic_interp(xp, fp, p)?;
            let (l, r) = (fp[0], fp[fp.len() - 1]);
            let wrapped = f64s(&x)?
                .into_iter()
                .map(|v| v.rem_euclid(p.abs()))
                .collect();
            x = DynArray::from_vec(wrapped, x.shape())?;
            (xp, fp, l, r)
        }
        None => (
            xp.to_vec(),
            fp.to_vec(),
            left.unwrap_or(fp[0]),
            right.unwrap_or(fp[fp.len() - 1]),
        ),
    };
    let out = DynArray::zeros(DType::F64, x.shape(), Order::C)?;
    let (nd, (p, s), so) = (x.ndim(), raw::<f64>(&x), out.element_strides());
    // SAFETY: `x` holds `f64`s; `out` is new and of its shape.
    unsafe {
        interp_raw(
            &xp,
            &fp,
            left,
            right,
            x.shape(),
            (p, &s[..nd]),
            (out.as_ptr().cast(), &so[..nd]),
        )
    };
    Ok(out)
}

/// `numpy.cov(m, y, rowvar, ddof=ddof, fweights, aweights, dtype)` for 1-D or 2-D inputs and a float
/// `dtype`: 0-d for a single variable.
pub fn cov(
    m: &DynArray,
    y: Option<&DynArray>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[f64]>,
    aweights: Option<&[f64]>,
    dtype: DType,
) -> Result<DynArray> {
    if m.ndim() > 2 || y.is_some_and(|y| y.ndim() > 2) {
        return Err(Error::InvalidValue);
    }
    with_float!(dtype, T => {
        let y = y.map(to_array::<T>).transpose()?;
        let w = |w: Option<&[f64]>| w.map(|w| w.iter().map(|&v| T::from_f64(v)).collect::<Vec<_>>());
        let (fw, aw) = (w(fweights), w(aweights));
        let (mat, squeeze) =
            crate::kernels::extra::cov_matrix(&to_array::<T>(m)?, y.as_ref(), rowvar, ddof, fw.as_deref(), aw.as_deref())?;
        DynArray::from_vec(mat.as_slice().to_vec(), if squeeze { &[] } else { mat.shape() })
    })
}

/// `numpy.corrcoef(x, y, rowvar, dtype)` for 1-D or 2-D inputs and a float `dtype`.
pub fn corrcoef(
    x: &DynArray,
    y: Option<&DynArray>,
    rowvar: bool,
    dtype: DType,
) -> Result<DynArray> {
    if x.ndim() > 2 || y.is_some_and(|y| y.ndim() > 2) {
        return Err(Error::InvalidValue);
    }
    with_float!(dtype, T => {
        let y = y.map(to_array::<T>).transpose()?;
        from_array(&crate::kernels::extra::corrcoef(&to_array::<T>(x)?, y.as_ref(), rowvar)?)
    })
}

/// `numpy.digitize(x, bins, right)`: the bin of each element as `intp`. An error for bins that are
/// not monotonic.
pub fn digitize(x: Arg, bins: &DynArray, right: bool) -> Result<DynArray> {
    if bins.ndim() != 1 || bins.is_empty() {
        return Err(Error::InvalidValue);
    }
    let (dtype, _) = Ufunc::LessEqual
        .types(&[x, Arg::Array(bins)])
        .ok_or(Error::InvalidValue)?;
    let x = settled(x, dtype)?;
    let out = DynArray::zeros(POSITION, x.shape(), Order::C)?;
    let (nd, so) = (x.ndim(), out.element_strides());
    with_real!(dtype, T => {
        let b = elements::<T>(bins, dtype)?;
        let (p, s) = raw::<T>(&x);
        // SAFETY: `x` holds `T`s; `out` is new, of its shape, and `intp` is `usize`.
        unsafe { digitize_raw::<T>(&b, right, x.shape(), (p, &s[..nd]), (out.as_ptr().cast(), &so[..nd]))? };
    });
    Ok(out)
}

/// The bins of [`histogram_bin_edges`].
#[derive(Clone, Copy, Debug)]
pub enum Bins<'a> {
    /// A count, a rule or edges given as numbers.
    Rule(HistBins<'a, f64>),
    /// Edges given as a 1-D array, kept in its type.
    Array(&'a DynArray),
}

fn monotonic(v: &[f64]) -> Result<()> {
    if v.windows(2).any(|w| w[0] > w[1] || w[0].is_nan()) || v.last().is_some_and(|x| x.is_nan()) {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

/// `HistBins` other than edges, for `T`.
fn rule<T>(b: HistBins<'_, f64>) -> Result<HistBins<'static, T>> {
    Ok(match b {
        HistBins::Count(k) => HistBins::Count(k),
        HistBins::Auto => HistBins::Auto,
        HistBins::Fd => HistBins::Fd,
        HistBins::Doane => HistBins::Doane,
        HistBins::Scott => HistBins::Scott,
        HistBins::Stone => HistBins::Stone,
        HistBins::Rice => HistBins::Rice,
        HistBins::Sturges => HistBins::Sturges,
        HistBins::Sqrt => HistBins::Sqrt,
        HistBins::Edges(_) => return Err(Error::InvalidValue),
    })
}

/// `numpy.histogram_bin_edges(a, bins, range)` without weights, in float32 for float32 `a` and
/// float64 otherwise; given edges come back as they are, if they never decrease. An error for bool
/// `a` and where NumPy would warn.
pub fn histogram_bin_edges(
    a: &DynArray,
    bins: Bins<'_>,
    range: Option<(f64, f64)>,
) -> Result<DynArray> {
    if a.dtype() == DType::Bool {
        return Err(Error::InvalidValue);
    }
    match bins {
        Bins::Array(e) if e.ndim() == 1 => {
            monotonic(&f64s(e)?)?;
            Ok(e.copy(Order::C))
        }
        Bins::Array(_) => Err(Error::InvalidValue),
        Bins::Rule(HistBins::Edges(v)) => {
            monotonic(v)?;
            DynArray::from_vec(v.to_vec(), &[v.len()])
        }
        Bins::Rule(b) => with_float!(float_for(a.dtype()), T => {
            let r = range.map(|(lo, hi)| (T::from_f64(lo), T::from_f64(hi)));
            let (edges, warn) = histogram_bin_edges_checked(&to_array::<T>(a)?, rule::<T>(b)?, r)?;
            if warn {
                return Err(Error::InvalidValue);
            }
            from_array(&edges)
        }),
    }
}

/// `numpy.histogramdd(samples, bins, range, density, weights)` of 1-D samples (`histogram2d` for
/// two), with counts or edges for bins: the float64 histogram and the edges of each sample, in
/// float32 for float32 samples and float64 otherwise.
pub fn histogramdd(
    samples: &[DynArray],
    bins: &[HistBins<'_, f64>],
    range: Option<&[(f64, f64)]>,
    density: bool,
    weights: Option<&[f64]>,
) -> Result<(DynArray, Vec<DynArray>)> {
    if samples.is_empty()
        || bins.len() != samples.len()
        || samples
            .iter()
            .any(|s| s.ndim() != 1 || s.dtype() == DType::Bool)
        || bins
            .iter()
            .any(|b| !matches!(b, HistBins::Count(_) | HistBins::Edges(_)))
        || (density && samples[0].is_empty())
    {
        return Err(Error::InvalidValue);
    }
    let coords = samples
        .iter()
        .map(to_array::<f64>)
        .collect::<Result<Vec<_>>>()?;
    let views: Vec<View<'_, f64>> = coords.iter().map(|a| a.view()).collect();
    let (hist, edges) = histogramdd_raw(&views, bins, range, density, weights)?;
    if density && hist.as_slice().iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidValue);
    }
    let edges = edges
        .iter()
        .zip(samples)
        .map(|(e, s)| from_array(e)?.astype(float_for(s.dtype())))
        .collect::<Result<_>>()?;
    Ok((from_array(&hist)?, edges))
}

/// `numpy.lexsort(keys, axis)` of keys of one shape, the last the primary one: `intp` indices.
#[allow(clippy::useless_conversion)] // the rank of some types is a u64 already
pub fn lexsort(keys: &[DynArray], axis: usize) -> Result<DynArray> {
    let shape = keys.first().ok_or(Error::InvalidValue)?.shape();
    if axis >= shape.len() || keys.iter().any(|k| k.shape() != shape) {
        return Err(Error::InvalidValue);
    }
    let ranks = keys
        .iter()
        .map(|k| {
            with_real!(k.dtype(), T => Ok(elements::<T>(k, k.dtype())?.iter().map(|x| x.rank().into()).collect::<Vec<u64>>()))
        })
        .collect::<Result<Vec<_>>>()?;
    let s = contiguous_strides(shape, 1, Order::C)?;
    let ptrs: Vec<_> = ranks
        .iter()
        .map(|r| (r.as_ptr(), &s[..shape.len()]))
        .collect();
    let out = DynArray::zeros(POSITION, shape, Order::C)?;
    let so = out.element_strides();
    // SAFETY: each rank vector holds one `u64` per element in row-major order; `out` is new.
    unsafe {
        lexsort_rows(
            shape,
            axis,
            &ptrs,
            (out.as_ptr().cast(), &so[..shape.len()]),
        )
    };
    Ok(out)
}

/// `numpy.isin(element, test, assume_unique, invert, kind)`, compared in their common type;
/// `table` (`kind='table'`) errors for floats as NumPy does.
pub fn isin(
    element: Arg,
    test: &DynArray,
    assume_unique: bool,
    invert: bool,
    table: bool,
) -> Result<DynArray> {
    let (dtype, _) = Ufunc::Equal
        .types(&[element, Arg::Array(test)])
        .ok_or(Error::InvalidValue)?;
    if table && is_float(dtype) {
        return Err(Error::InvalidValue);
    }
    let el = settled(element, dtype)?;
    let out = DynArray::zeros(DType::Bool, el.shape(), Order::C)?;
    let (nd, so) = (el.ndim(), out.element_strides());
    with_real!(dtype, T => {
        let t = elements::<T>(test, dtype)?;
        let (p, s) = raw::<T>(&el);
        // SAFETY: `el` holds `T`s; `out` is new bools of its shape.
        unsafe { isin_raw::<T>(el.shape(), (p, &s[..nd]), &t, assume_unique, invert, (out.as_ptr().cast(), &so[..nd])) };
    });
    Ok(out)
}

/// The type of a set operation on `a` and `b` (that of `a + b`), refusing NaNs if `no_nan`.
fn set_type(a: &DynArray, b: &DynArray, no_nan: bool) -> Result<DType> {
    if no_nan && (any_nan(a)? || any_nan(b)?) {
        return Err(Error::InvalidValue); // NaN is not NaN
    }
    Ok(Ufunc::Add
        .types(&[Arg::Array(a), Arg::Array(b)])
        .ok_or(Error::InvalidValue)?
        .0)
}

fn row<T: Item>(v: Vec<T>) -> Result<DynArray> {
    let n = v.len();
    DynArray::from_vec(v, &[n])
}

/// `numpy.intersect1d(a, b, assume_unique, return_indices)`: the values, and with `return_indices`
/// where they are in each. An error for NaNs.
pub fn intersect1d(
    a: &DynArray,
    b: &DynArray,
    assume_unique: bool,
    return_indices: bool,
) -> Result<Vec<DynArray>> {
    let dtype = set_type(a, b, true)?;
    with_real!(dtype, T => {
        let (x, y) = (elements::<T>(a, dtype)?, elements::<T>(b, dtype)?);
        let (v, i, j) = intersect1d_raw(&x, &y, assume_unique, return_indices);
        let mut out = vec![row(v)?];
        if return_indices {
            let (ni, nj) = (i.len(), j.len());
            out.push(pos_vec_to_dyn(i, &[ni])?);
            out.push(pos_vec_to_dyn(j, &[nj])?);
        }
        Ok(out)
    })
}

/// `numpy.union1d(a, b)`.
pub fn union1d(a: &DynArray, b: &DynArray) -> Result<DynArray> {
    let dtype = set_type(a, b, false)?;
    with_real!(dtype, T => row(union1d_raw(&elements::<T>(a, dtype)?, &elements::<T>(b, dtype)?)))
}

/// `numpy.setxor1d(a, b, assume_unique)`. An error for NaNs.
pub fn setxor1d(a: &DynArray, b: &DynArray, assume_unique: bool) -> Result<DynArray> {
    let dtype = set_type(a, b, true)?;
    with_real!(dtype, T => {
        row(setxor1d_raw(&elements::<T>(a, dtype)?, &elements::<T>(b, dtype)?, assume_unique))
    })
}

/// `numpy.setdiff1d(a, b, assume_unique)`: the values of `a`, in its type, that are not in `b`,
/// compared in the type `numpy.equal` uses. An error for NaNs.
pub fn setdiff1d(a: &DynArray, b: &DynArray, assume_unique: bool) -> Result<DynArray> {
    if any_nan(a)? || any_nan(b)? {
        return Err(Error::InvalidValue);
    }
    let (cmp, _) = Ufunc::Equal
        .types(&[Arg::Array(a), Arg::Array(b)])
        .ok_or(Error::InvalidValue)?;
    let own = a.dtype();
    if own == cmp {
        return with_real!(own, T => {
            row(setdiff1d_raw(&elements::<T>(a, own)?, &elements::<T>(b, own)?, assume_unique))
        });
    }
    // `a` made unique in its own type, each value then looked for in `b` in the common one.
    let first: Vec<usize> = if assume_unique {
        (0..a.len()).collect()
    } else {
        with_real!(own, T => distinct_all(&elements::<T>(a, own)?).1)
    };
    let keep: Vec<usize> = with_real!(cmp, C => {
        let x = elements::<C>(a, cmp)?;
        let mut keys: Vec<_> = elements::<C>(b, cmp)?.iter().map(|v| v.rank()).collect();
        keys.sort_unstable();
        keys.dedup();
        first.into_iter().filter(|&i| keys.binary_search(&x[i].rank()).is_err()).collect()
    });
    with_real!(own, T => {
        let x = elements::<T>(a, own)?;
        row(keep.iter().map(|&i| x[i]).collect())
    })
}

/// The Array API's `unique_all` and kin (`numpy.unique` of the flattened `x` with what is asked);
/// a 0-d `x` is one element and has a 0-d inverse. An error for NaNs, which these never merge.
pub fn unique(x: &DynArray, index: bool, inverse: bool, counts: bool) -> Result<UniqueDyn> {
    if any_nan(x)? {
        return Err(Error::InvalidValue);
    }
    if x.ndim() > 0 {
        return unique_raw(x, index, inverse, counts);
    }
    let mut u = unique_raw(
        &x.reshape(&[1]).ok_or(Error::InvalidValue)?,
        index,
        inverse,
        counts,
    )?;
    u.inverse = u
        .inverse
        .map(|i| i.reshape(&[]).ok_or(Error::InvalidValue))
        .transpose()?;
    Ok(u)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn differences() {
        let a = arr(vec![1i32, 2, 4, 7], &[4]);
        assert_eq!(
            diff(&a, 1, 0, None, None).unwrap().to_vec::<i32>().unwrap(),
            [1, 2, 3]
        );
        let zero = arr(vec![0i64], &[]);
        let ten = arr(vec![10.5f64], &[]);
        let d = diff(&a, 1, 0, Some(&zero), Some(&ten)).unwrap();
        assert_eq!(d.to_vec::<f64>().unwrap(), [1.0, 1.0, 2.0, 3.0, 3.5]);
        let b = arr(
            vec![true, false, false]
                .into_iter()
                .map(RawBool::from)
                .collect(),
            &[3],
        );
        let x = diff(&b, 1, 0, None, None)
            .unwrap()
            .to_vec::<RawBool>()
            .unwrap();
        assert_eq!(
            x.iter().map(|&v| bool::from(v)).collect::<Vec<_>>(),
            [true, false]
        );

        let s = arr(vec![1i16, 2, 4], &[3]);
        let begin = arr(vec![-9i64], &[]);
        let e = ediff1d(&s, None, Some(&begin)).unwrap();
        assert_eq!(e.to_vec::<i16>().unwrap(), [-9, 1, 2]);
        assert!(ediff1d(&s, Some(&ten), None).is_err()); // float to int16 is not same_kind

        let f = arr(vec![1.0f64, 2.0, 4.0, 7.0], &[4]);
        let g = gradient(&f, &[Spacing::Uniform(1.0)], &[0], 1).unwrap();
        assert_eq!(g[0].to_vec::<f64>().unwrap(), [1.0, 1.5, 2.5, 3.0]);
        assert!(gradient(&f, &[Spacing::Uniform(1.0)], &[0], 3).is_err());
    }

    #[test]
    fn integrals_and_filters() {
        let y = arr(vec![1.0f32, 2.0, 4.0], &[3]);
        let t = trapezoid(&y, None, Arg::Float(2.0), 0).unwrap();
        assert_eq!(
            (t.dtype(), t.to_vec::<f32>().unwrap()),
            (DType::F32, vec![9.0])
        );
        let wide = arr(vec![2.0f64], &[]);
        assert_eq!(
            trapezoid(&y, None, Arg::Array(&wide), 0).unwrap().dtype(),
            DType::F64
        );

        let a = arr(vec![1i32, 2, 3], &[3]);
        let v = arr(vec![0i32, 1, 2], &[3]);
        let c = convolve(Arg::Array(&a), Arg::Array(&v), ConvolveMode::Full).unwrap();
        assert_eq!(c.to_vec::<i32>().unwrap(), [0, 1, 4, 7, 6]);
        let c = correlate(Arg::Array(&a), Arg::Array(&v), ConvolveMode::Valid).unwrap();
        assert_eq!(c.to_vec::<i32>().unwrap(), [8]);

        let x = interp(
            Arg::Float(1.5),
            &[1.0, 2.0],
            &[10.0, 20.0],
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!((x.ndim(), x.to_vec::<f64>().unwrap()), (0, vec![15.0]));
        assert!(interp(Arg::Float(1.0), &[], &[], None, None, None).is_err());
    }

    #[test]
    fn statistics_and_bins() {
        let m = arr(vec![0.0f64, 1.0, 2.0, 2.0, 1.0, 0.0], &[2, 3]);
        let c = cov(&m, None, true, 1, None, None, DType::F64).unwrap();
        assert_eq!(c.to_vec::<f64>().unwrap(), [1.0, -1.0, -1.0, 1.0]);
        let r = corrcoef(&m, None, true, DType::F32).unwrap();
        assert_eq!((r.dtype(), r.shape()), (DType::F32, &[2usize, 2][..]));

        let bins = arr(vec![0.0f64, 1.0, 2.0], &[3]);
        let x = arr(vec![-1.0f64, 0.5, 1.5, 3.0], &[4]);
        let d = digitize(Arg::Array(&x), &bins, false).unwrap();
        assert_eq!(d.to_vec::<i64>().unwrap(), [0, 1, 2, 3]);
        assert!(digitize(Arg::Int(1), &arr(vec![1.0f64, 3.0, 2.0], &[3]), false).is_err());

        let e = histogram_bin_edges(&x, Bins::Rule(HistBins::Count(2)), Some((0.0, 4.0))).unwrap();
        assert_eq!(e.to_vec::<f64>().unwrap(), [0.0, 2.0, 4.0]);
        let ints = arr(vec![1i32, 3], &[2]);
        let kept = histogram_bin_edges(&x, Bins::Array(&ints), None).unwrap();
        assert_eq!(kept.to_vec::<i32>().unwrap(), [1, 3]);
        let (h, edges) = histogramdd(
            &[x.clone(), x.clone()],
            &[HistBins::Count(2); 2],
            None,
            false,
            None,
        )
        .unwrap();
        assert_eq!((h.shape(), edges.len()), (&[2usize, 2][..], 2));
        assert_eq!(h.to_vec::<f64>().unwrap().iter().sum::<f64>(), 4.0);
    }

    #[test]
    fn sort_keys_and_sets() {
        let a = arr(vec![1i64, 2, 1, 2], &[4]);
        let b = arr(vec![3.0f32, 1.0, 2.0, 1.0], &[4]);
        let l = lexsort(&[b, a.clone()], 0).unwrap();
        assert_eq!(l.to_vec::<i64>().unwrap(), [2, 0, 1, 3]);

        let t = arr(vec![2i64, 5], &[2]);
        let i = isin(Arg::Array(&a), &t, false, false, false).unwrap();
        assert_eq!(
            i.to_vec::<RawBool>()
                .unwrap()
                .iter()
                .filter(|v| bool::from(**v))
                .count(),
            2
        );
        let floats = arr(vec![2.0f64], &[1]);
        assert!(isin(Arg::Int(2), &floats, false, false, true).is_err());

        let c = arr(vec![2i32, 4], &[2]);
        let both = intersect1d(&a, &c, false, true).unwrap();
        assert_eq!(both[0].to_vec::<i64>().unwrap(), [2]);
        assert_eq!(both[1].to_vec::<i64>().unwrap(), [1]);
        assert_eq!(union1d(&a, &c).unwrap().to_vec::<i64>().unwrap(), [1, 2, 4]);
        assert_eq!(
            setxor1d(&a, &c, false).unwrap().to_vec::<i64>().unwrap(),
            [1, 4]
        );
        let small = arr(vec![3i32, 1, 2, 2], &[4]);
        assert_eq!(
            setdiff1d(&small, &t, false)
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [1, 3]
        );
        let nan = arr(vec![f64::NAN], &[1]);
        assert!(intersect1d(&nan, &nan, false, false).is_err());

        let z = arr(vec![5i64], &[]);
        let u = unique(&z, true, true, true).unwrap();
        assert_eq!(u.inverse.unwrap().ndim(), 0);
        assert_eq!(u.values.to_vec::<i64>().unwrap(), [5]);
        assert!(unique(&nan, false, false, false).is_err());
    }
}
