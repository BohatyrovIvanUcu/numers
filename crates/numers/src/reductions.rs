//! NumPy's reductions on [`DynArray`]s of any real type: `sum`, `mean`, `var`, `argmax` and
//! the rest, over all axes or some, with NumPy's types and summation order.
//!
//! ```
//! use numers::reductions::{Reduction, reduce};
//! use numers::{DType, DynArray};
//!
//! let a = DynArray::from_vec(vec![1i8, 2, 3, 4, 5, 6], &[2, 3])?;
//! let s = reduce(&a, Reduction::Sum, Some(&[0]), false, 0)?;
//! assert_eq!(s.dtype(), DType::I64); // small integers are summed as int64
//! assert_eq!(s.to_vec::<i64>(), Some(vec![5, 7, 9]));
//! let m = reduce(&a, Reduction::Mean, None, false, 0)?;
//! assert_eq!(m.to_vec::<f64>(), Some(vec![3.5])); // 0-d
//! # Ok::<(), numers::Error>(())
//! ```

use crate::array::{Error, MAX_NDIM, Result};
use crate::dyn_array::{DType, DynArray, Order};
use crate::element::{Cast, Element, Float, Number, RawBool, Reduce};
use crate::reduce::{Extreme, NUMPY_BUFFER, any, arg, extreme, fold};
use crate::walk::axis_order;

/// What [`reduce`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reduction {
    Sum,
    Prod,
    Max,
    Min,
    Mean,
    Var,
    Std,
    Any,
    All,
    Argmax,
    Argmin,
    /// The Euclidean norm, `numpy.linalg.norm`.
    Norm,
}
use Reduction::*;

/// The type of positions, `numpy.intp`.
const POSITION: DType = if size_of::<usize>() == 8 {
    DType::I64
} else {
    DType::I32
};

/// The type of the result of `what` for elements of `dtype`, as NumPy has it. `None` for types
/// numers does not reduce.
pub fn result_dtype(what: Reduction, dtype: DType) -> Option<DType> {
    let float = matches!(dtype, DType::F32 | DType::F64);
    let real = !matches!(dtype, DType::C64 | DType::C128 | DType::Opaque { .. });
    real.then_some(match what {
        Sum | Prod if float || dtype.size() == 8 => dtype,
        Sum | Prod if matches!(dtype, DType::U8 | DType::U16 | DType::U32) => DType::U64,
        Sum | Prod => DType::I64,
        Max | Min => dtype,
        Mean | Var | Std | Norm if float => dtype,
        Mean | Var | Std | Norm => DType::F64,
        Any | All => DType::Bool,
        Argmax | Argmin => POSITION,
    })
}

/// `what` over `axes` (all of them for `None`), as NumPy's methods: `a.sum(axis, keepdims=...)`,
/// `a.var(axis, ddof=...)`. A 0-d array if every axis goes.
///
/// Errors where NumPy fails or warns: an axis out of range or named twice, nothing to average or
/// take the extremes of, `argmax` over several axes, and 0-d inputs (NumPy's scalars do those).
pub fn reduce(
    a: &DynArray,
    what: Reduction,
    axes: Option<&[usize]>,
    keepdims: bool,
    ddof: i64,
) -> Result<DynArray> {
    let (shape, ndim) = (a.shape(), a.ndim());
    let dtype = result_dtype(what, a.dtype()).ok_or(Error::InvalidValue)?;
    if ndim == 0 {
        return Err(Error::InvalidValue);
    }
    let mut lost = [false; MAX_NDIM];
    match axes {
        None => lost[..ndim].fill(true),
        Some(axes) => {
            for &axis in axes {
                if axis >= ndim {
                    return Err(Error::AxisOutOfRange { axis, ndim });
                }
                if std::mem::replace(&mut lost[axis], true) {
                    return Err(Error::InvalidValue);
                }
            }
        }
    }
    let mut strides = a.element_strides();
    for i in (0..ndim).filter(|&i| shape[i] == 1) {
        strides[i] = 0; // means nothing and must not influence the layout of the result
    }

    // The shape of the result, and how it lies in memory: like the input.
    let (mut left, mut left_strides, mut count) = (Vec::new(), Vec::new(), 1);
    for i in 0..ndim {
        if lost[i] {
            count *= shape[i];
            if keepdims {
                left.push(1);
                left_strides.push(0);
            }
        } else {
            left.push(shape[i]);
            left_strides.push(strides[i]);
        }
    }
    let n = count as i64 - if matches!(what, Var | Std) { ddof } else { 0 };
    if (n <= 0 || count == 0) && !matches!(what, Sum | Prod | Any | All | Norm) {
        return Err(Error::Empty);
    }
    let is_arg = matches!(what, Argmax | Argmin);
    let gone = lost[..ndim].iter().filter(|&&x| x).count();
    if is_arg && gone != 1 && ndim > 1 {
        return Err(Error::InvalidValue); // positions in the flattened array
    }

    // Positions come in C order, whatever the input is.
    let kept = left.len();
    let order = if is_arg {
        std::array::from_fn(|i| i)
    } else {
        axis_order(kept, &[&left_strides])
    };
    let order = &order[..kept];
    let laid: Vec<usize> = order.iter().map(|&i| left[i]).collect();
    let mut back = [0; MAX_NDIM];
    for (i, &axis) in order.iter().enumerate() {
        back[axis] = i;
    }
    let result = DynArray::zeros(dtype, &laid, Order::C)?.permute(&back[..kept])?;

    // The strides of the result along every axis of the input, 0 where it has none.
    let rs = result.element_strides();
    let mut out = [0; MAX_NDIM];
    let mut from = 0;
    for i in 0..ndim {
        if !lost[i] {
            out[i] = rs[from];
        }
        from += (!lost[i] || keepdims) as usize;
    }
    let c = Call {
        shape,
        a: a.as_ptr(),
        strides: &strides[..ndim],
        out: result.as_ptr(),
        out_strides: &out[..ndim],
        results: result.len(),
        n: n as f64,
        count: count as f64,
        axis: lost[..ndim].iter().position(|&x| x).unwrap_or(0),
        all: gone == ndim,
    };
    macro_rules! go {
        ($($d:ident $t:ty),*) => {
            match a.dtype() {
                // SAFETY: `a` holds `$t`s; `result` is new, contiguous and of `dtype`, the type
                // `run` writes; the strides fit `shape`.
                $(DType::$d => unsafe { run::<$t>(what, &c) },)*
                _ => unreachable!("result_dtype took only real types"),
            }
        };
    }
    go!(Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64,
        F32 f32, F64 f64);
    Ok(result)
}

struct Call<'a> {
    shape: &'a [usize],
    a: *const u8,
    /// In elements, like `out_strides`.
    strides: &'a [isize],
    out: *mut u8,
    /// 0 along the axes that disappear.
    out_strides: &'a [isize],
    results: usize,
    count: f64,
    /// `count` minus `ddof`
    n: f64,
    /// The only one that disappears, for `argmax`.
    axis: usize,
    /// Everything becomes one number.
    all: bool,
}

impl Call<'_> {
    unsafe fn fold<const L: usize, T: Copy, R: Copy>(
        &self,
        out: *mut R,
        start: R,
        load: impl Fn(T) -> R,
        op: impl Fn(R, R) -> R,
        chunk: usize,
    ) {
        unsafe {
            self.each(out, |_| start);
            let zeros = [0; MAX_NDIM];
            fold::<L, T, (), R>(
                self.shape,
                (self.a.cast(), self.strides),
                (&(), &zeros[..self.shape.len()]),
                (out, self.out_strides),
                |x, _| load(x),
                op,
                chunk,
                NUMPY_BUFFER,
            )
        }
    }

    /// The result is always one contiguous block.
    unsafe fn each<R: Copy>(&self, out: *mut R, f: impl Fn(*mut R) -> R) {
        for i in 0..self.results {
            unsafe { out.add(i).write(f(out.add(i))) };
        }
    }
}

unsafe fn run<T: Reduce>(what: Reduction, c: &Call) {
    const ALL: usize = usize::MAX;
    let a = (c.a.cast::<T>(), c.strides);
    unsafe {
        match what {
            Sum => {
                let (out, zero) = (c.out.cast(), T::Sum::default());
                if T::FLOAT {
                    c.fold::<8, T, T::Sum>(out, zero, T::cast, T::Sum::add, ALL)
                } else {
                    c.fold::<1, T, T::Sum>(out, zero, T::cast, T::Sum::add, ALL)
                }
            }
            Prod => c.fold::<1, T, T::Sum>(c.out.cast(), T::ONE, T::cast, T::Sum::multiply, ALL),
            Max | Min => {
                let what = if what == Max {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                c.each::<T>(c.out.cast(), |_| what.start());
                extreme(c.shape, a, (c.out.cast(), c.out_strides), what);
            }
            Mean => mean::<T>(c, c.out.cast()),
            Var | Std => {
                let out = c.out.cast::<T::Mean>();
                let mut means = vec![T::Mean::default(); c.results];
                mean::<T>(c, means.as_mut_ptr());
                c.each(out, |_| T::Mean::default());
                fold::<8, T, T::Mean, T::Mean>(
                    c.shape,
                    a,
                    (means.as_ptr(), c.out_strides),
                    (out, c.out_strides),
                    |x, mean| {
                        let d = Cast::<T::Mean>::cast(x).subtract(mean);
                        d.multiply(d)
                    },
                    T::Mean::add,
                    ALL,
                    ALL, // NumPy sums the squares as a temporary array
                );
                c.each(out, |x| {
                    let var = T::average(*x, c.n);
                    if what == Std { var.sqrt() } else { var }
                });
            }
            Norm => {
                let out = c.out.cast::<T::Mean>();
                let square = |x: T| {
                    let x: T::Mean = Cast::<T::Mean>::cast(x);
                    x.multiply(x)
                };
                c.fold::<16, T, T::Mean>(out, T::Mean::default(), square, T::Mean::add, ALL);
                c.each(out, |x| (*x).sqrt());
            }
            Any if c.all => {
                let found = any(c.shape, a, T::truthy);
                c.out.cast::<RawBool>().write(found.into());
            }
            All if c.all => {
                let found = any(c.shape, a, |x: T| !x.truthy());
                c.out.cast::<RawBool>().write((!found).into());
            }
            Any => c.fold::<1, T, u8>(c.out, 0, |x| x.truthy() as u8, |x, y| x | y, ALL),
            All => c.fold::<1, T, u8>(c.out, 1, |x| x.truthy() as u8, |x, y| x & y, ALL),
            Argmax | Argmin => {
                let what = if what == Argmax {
                    Extreme::Largest
                } else {
                    Extreme::Smallest
                };
                arg(c.shape, c.axis, a, (c.out.cast(), c.out_strides), what)
            }
        }
    }
}

unsafe fn mean<T: Reduce>(c: &Call, out: *mut T::Mean) {
    // NumPy converts integers in a buffer of this size and sums each piece on its own.
    let chunk = if T::FLOAT { usize::MAX } else { 8192 };
    unsafe {
        c.fold::<8, T, T::Mean>(out, T::Mean::default(), T::cast, T::Mean::add, chunk);
        c.each(out, |x| T::average(*x, c.count));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dyn_array::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn axes_types_and_layout() {
        let a = arr(vec![1u8, 2, 3, 4, 5, 6], &[2, 3]);
        let s = reduce(&a, Sum, Some(&[1]), false, 0).unwrap();
        assert_eq!(
            (s.dtype(), s.to_vec::<u64>()),
            (DType::U64, Some(vec![6, 15]))
        );
        let k = reduce(&a, Max, Some(&[0]), true, 0).unwrap();
        assert_eq!(
            (k.shape(), k.to_vec::<u8>()),
            (&[1, 3][..], Some(vec![4, 5, 6]))
        );
        let v = reduce(&a, Var, None, false, 1).unwrap();
        assert_eq!((v.ndim(), v.to_vec::<f64>()), (0, Some(vec![3.5])));
        let p = reduce(&a, Argmax, Some(&[1]), false, 0).unwrap();
        assert_eq!(p.dtype(), POSITION);
        let f = arr(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).t();
        let m = reduce(&f, Mean, Some(&[1]), false, 0).unwrap();
        assert_eq!(
            (m.dtype(), m.to_vec::<f32>()),
            (DType::F32, Some(vec![2.5, 3.5, 4.5]))
        );
        let b = arr(vec![RawBool(0), RawBool(1)], &[2]);
        assert!(
            reduce(&b, Any, None, false, 0).unwrap().to_vec::<RawBool>() == Some(vec![RawBool(1)])
        );
    }

    #[test]
    fn refuses_what_numpy_refuses() {
        let a = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let empty = arr(Vec::<f64>::new(), &[0]);
        assert!(reduce(&a, Sum, Some(&[2]), false, 0).is_err());
        assert!(reduce(&a, Sum, Some(&[0, 0]), false, 0).is_err());
        assert!(reduce(&a, Argmax, None, false, 0).is_err());
        assert!(reduce(&empty, Mean, None, false, 0).is_err());
        assert_eq!(
            reduce(&empty, Sum, None, false, 0).unwrap().to_vec::<f64>(),
            Some(vec![0.0])
        );
    }
}
