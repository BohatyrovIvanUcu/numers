//! Dynamic-dtype operations on [`DynArray`]s: `where_dyn`, `clip_dyn`, and `matmul_dyn`.

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::{Casting, can_cast};
use crate::error::{Error, Result};
use crate::kernels::element::{Element, RawBool};
use crate::kernels::linalg::matmul_raw;
use crate::kernels::walk::{axis_order, broadcast_shape, broadcast_strides, ternary};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::ufunc::{Arg, Ufunc, alloc_k_order, assign, common, same, shares, write_scalar};

/// Evaluates `$body` with `$t` as the Rust type of `$dtype` (any real type).
macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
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
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => $else,
        }
    };
}

fn is_real(d: DType) -> bool {
    !matches!(d, DType::C64 | DType::C128 | DType::Opaque { .. })
}

struct Prepared {
    owned: Option<DynArray>,
    slot: u64,
    strides: [isize; MAX_NDIM],
}

fn shape_of<'a>(a: Arg<'a>) -> &'a [usize] {
    match a {
        Arg::Array(x) => x.shape(),
        _ => &[],
    }
}

fn broadcast3(args: &[Arg; 3]) -> Result<([usize; MAX_NDIM], usize, [[isize; MAX_NDIM]; 3])> {
    let (s01, nd01) = broadcast_shape(shape_of(args[0]), shape_of(args[1]))?;
    let (shape_buf, ndim) = broadcast_shape(&s01[..nd01], shape_of(args[2]))?;
    let shape = &shape_buf[..ndim];
    let mut strides = [[0isize; MAX_NDIM]; 3];
    for (dst, &arg) in strides.iter_mut().zip(args.iter()) {
        if let Arg::Array(x) = arg {
            let es = x.element_strides();
            *dst = broadcast_strides(x.shape(), &es[..x.ndim()], shape)?;
        }
    }
    Ok((shape_buf, ndim, strides))
}

fn prepare_arg(arg: Arg, dtype: DType, shape: &[usize], slot: &mut u64) -> Result<Prepared> {
    match arg {
        Arg::Array(x) => {
            let arr = x.astype(dtype)?;
            let es = arr.element_strides();
            let strides = broadcast_strides(arr.shape(), &es[..arr.ndim()], shape)?;
            Ok(Prepared {
                owned: Some(arr),
                slot: 0,
                strides,
            })
        }
        other => {
            write_scalar(other, dtype, slot)?;
            Ok(Prepared {
                owned: None,
                slot: *slot,
                strides: [0; MAX_NDIM],
            })
        }
    }
}

impl Prepared {
    fn ptr(&self) -> *const u8 {
        match &self.owned {
            Some(a) => a.as_ptr().cast_const(),
            None => (&raw const self.slot).cast(),
        }
    }
}

/// `numpy.where(condition, x, y)` on [`DynArray`]s and scalar [`Arg`]s.
pub fn where_dyn(cond: &DynArray, x: Arg, y: Arg) -> Result<DynArray> {
    if !is_real(cond.dtype()) {
        return Err(Error::InvalidValue);
    }
    let dtype = if !matches!(x, Arg::Array(_)) && !matches!(y, Arg::Array(_)) {
        if matches!(x, Arg::Int(_)) && matches!(y, Arg::Int(_)) {
            DType::parse("int")?
        } else {
            DType::F64
        }
    } else {
        common(Ufunc::Add, &[x, y]).ok_or(Error::InvalidValue)?
    };
    if !is_real(dtype) {
        return Err(Error::InvalidValue);
    }

    let args = [Arg::Array(cond), x, y];
    let (shape_buf, ndim, orig_strides) = broadcast3(&args)?;
    let shape = &shape_buf[..ndim];
    let out = alloc_k_order(
        dtype,
        shape,
        &[
            &orig_strides[0][..ndim],
            &orig_strides[1][..ndim],
            &orig_strides[2][..ndim],
        ],
    )?;

    let (mut s0, mut s1, mut s2) = (0u64, 0u64, 0u64);
    let p0 = prepare_arg(args[0], DType::Bool, shape, &mut s0)?;
    let p1 = prepare_arg(args[1], dtype, shape, &mut s1)?;
    let p2 = prepare_arg(args[2], dtype, shape, &mut s2)?;
    let so = out.element_strides();

    with_real!(
        dtype,
        T => {
            // SAFETY: `p0` holds `RawBool`, `p1`/`p2`/`out` hold `T`; strides fit `shape`.
            unsafe {
                ternary::<RawBool, T, T, T>(
                    shape,
                    (p0.ptr().cast(), &p0.strides[..ndim]),
                    (p1.ptr().cast(), &p1.strides[..ndim]),
                    (p2.ptr().cast(), &p2.strides[..ndim]),
                    (out.as_ptr().cast(), &so[..ndim]),
                    |c, a, b| if bool::from(c) { a } else { b },
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// `numpy.clip(a, low, high)` on [`DynArray`]s and scalar [`Arg`]s, into `out` if given.
pub fn clip_dyn(a: Arg, low: Arg, high: Arg, out: Option<&DynArray>) -> Result<DynArray> {
    let args = [a, low, high];
    let dtype = common(Ufunc::Maximum, &args).ok_or(Error::InvalidValue)?;
    if !is_real(dtype) {
        return Err(Error::InvalidValue);
    }
    let (shape_buf, ndim, orig_strides) = broadcast3(&args)?;
    let shape = &shape_buf[..ndim];

    if let Some(out) = out {
        if out.shape() != shape {
            return Err(Error::ShapeMismatch);
        }
        if !out.is_writeable() || !can_cast(dtype, out.dtype(), Casting::SameKind) {
            return Err(Error::InvalidValue);
        }
        let direct = out.dtype() == dtype
            && args.iter().all(|arg| match arg {
                Arg::Array(x) => !shares(x, out) || (x.dtype() == dtype && same(x, out)),
                _ => true,
            });
        if !direct {
            let tmp = clip_dyn(a, low, high, None)?;
            assign(out, &tmp)?;
            return Ok(out.clone());
        }
    }

    let target = match out {
        Some(out) => out.clone(),
        None => alloc_k_order(
            dtype,
            shape,
            &[
                &orig_strides[0][..ndim],
                &orig_strides[1][..ndim],
                &orig_strides[2][..ndim],
            ],
        )?,
    };

    let (mut s0, mut s1, mut s2) = (0u64, 0u64, 0u64);
    let p0 = prepare_arg(args[0], dtype, shape, &mut s0)?;
    let p1 = prepare_arg(args[1], dtype, shape, &mut s1)?;
    let p2 = prepare_arg(args[2], dtype, shape, &mut s2)?;
    let so = target.element_strides();

    with_real!(
        dtype,
        T => {
            // SAFETY: all inputs and `target` hold `T`; strides fit `shape` and do not alias
            // incompatibly.
            unsafe {
                ternary::<T, T, T, T>(
                    shape,
                    (p0.ptr().cast(), &p0.strides[..ndim]),
                    (p1.ptr().cast(), &p1.strides[..ndim]),
                    (p2.ptr().cast(), &p2.strides[..ndim]),
                    (target.as_ptr().cast(), &so[..ndim]),
                    <T as Element>::clip,
                );
            }
            Ok(target)
        },
        Err(Error::InvalidValue)
    )
}

/// Matrix product `a @ b` on [`DynArray`]s, into `out` if given.
pub fn matmul_dyn(a: &DynArray, b: &DynArray, out: Option<&DynArray>) -> Result<DynArray> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let (dtype, _) = Ufunc::Multiply
        .types(&[Arg::Array(a), Arg::Array(b)])
        .ok_or(Error::InvalidValue)?;
    if !is_real(dtype) {
        return Err(Error::InvalidValue);
    }

    let outer_a = a.ndim().saturating_sub(2);
    let outer_b = b.ndim().saturating_sub(2);
    let (stack_buf, stack_ndim) = broadcast_shape(&a.shape()[..outer_a], &b.shape()[..outer_b])?;
    let stack = &stack_buf[..stack_ndim];

    let core_dims = |x: &DynArray, is_rhs: bool| {
        let es = x.element_strides();
        if x.ndim() == 1 {
            if is_rhs {
                ([x.shape()[0], 1], [es[0], 0])
            } else {
                ([1, x.shape()[0]], [0, es[0]])
            }
        } else {
            let n = x.ndim();
            ([x.shape()[n - 2], x.shape()[n - 1]], [es[n - 2], es[n - 1]])
        }
    };
    let (([m, k], sa_core), ([l, n], sb_core)) = (core_dims(a, false), core_dims(b, true));
    if k != l {
        return Err(Error::ShapeMismatch);
    }

    let mut out_shape = Vec::with_capacity(stack_ndim + 2);
    out_shape.extend_from_slice(stack);
    if a.ndim() > 1 {
        out_shape.push(m);
    }
    if b.ndim() > 1 {
        out_shape.push(n);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }

    let orig_sa_stack = broadcast_strides(
        &a.shape()[..outer_a],
        &a.element_strides()[..outer_a],
        stack,
    )?;
    let orig_sb_stack = broadcast_strides(
        &b.shape()[..outer_b],
        &b.element_strides()[..outer_b],
        stack,
    )?;

    if let Some(out) = out {
        if out.shape() != out_shape.as_slice() {
            return Err(Error::ShapeMismatch);
        }
        if !out.is_writeable() || !can_cast(dtype, out.dtype(), Casting::SameKind) {
            return Err(Error::InvalidValue);
        }
        let repeats = out
            .shape()
            .iter()
            .zip(out.strides())
            .any(|(&len, &s)| len > 1 && s == 0);
        let direct = out.dtype() == dtype && !repeats && !shares(a, out) && !shares(b, out);
        if !direct {
            let tmp = matmul_dyn(a, b, None)?;
            assign(out, &tmp)?;
            return Ok(out.clone());
        }
    }

    let target = match out {
        Some(out) => out.clone(),
        None => {
            // Stack axes follow NumPy's "K" order; inner matrix axes are C-contiguous.
            let stack_order = axis_order(
                stack_ndim,
                &[&orig_sa_stack[..stack_ndim], &orig_sb_stack[..stack_ndim]],
            );
            let out_ndim = out_shape.len();
            let mut order = [0usize; MAX_NDIM];
            order[..stack_ndim].copy_from_slice(&stack_order[..stack_ndim]);
            for (i, slot) in order[stack_ndim..out_ndim].iter_mut().enumerate() {
                *slot = stack_ndim + i;
            }
            let mut laid = [0usize; MAX_NDIM];
            let mut back = [0usize; MAX_NDIM];
            for (i, &ax) in order[..out_ndim].iter().enumerate() {
                laid[i] = out_shape[ax];
                back[ax] = i;
            }
            DynArray::zeros(dtype, &laid[..out_ndim], Order::C)?.permute(&back[..out_ndim])?
        }
    };

    let ca = a.astype(dtype)?;
    let cb = b.astype(dtype)?;
    let ca_stack = broadcast_strides(
        &ca.shape()[..outer_a],
        &ca.element_strides()[..outer_a],
        stack,
    )?;
    let cb_stack = broadcast_strides(
        &cb.shape()[..outer_b],
        &cb.element_strides()[..outer_b],
        stack,
    )?;
    let (_, ca_core) = core_dims(&ca, false);
    let (_, cb_core) = core_dims(&cb, true);

    let mut sa = [0isize; MAX_NDIM + 2];
    let mut sb = [0isize; MAX_NDIM + 2];
    sa[..stack_ndim].copy_from_slice(&ca_stack[..stack_ndim]);
    sa[stack_ndim..stack_ndim + 2].copy_from_slice(&ca_core);
    sb[..stack_ndim].copy_from_slice(&cb_stack[..stack_ndim]);
    sb[stack_ndim..stack_ndim + 2].copy_from_slice(&cb_core);
    let _ = (sa_core, sb_core);

    let rs = target.element_strides();
    let mut so = [0isize; MAX_NDIM + 2];
    so[..stack_ndim].copy_from_slice(&rs[..stack_ndim]);
    let mut next = stack_ndim;
    if a.ndim() > 1 {
        so[stack_ndim] = rs[next];
        next += 1;
    }
    if b.ndim() > 1 {
        so[stack_ndim + 1] = rs[next];
    }

    let sa = &sa[..stack_ndim + 2];
    let sb = &sb[..stack_ndim + 2];
    let so = &so[..stack_ndim + 2];

    macro_rules! go {
        ($($d:ident $t:ty),*) => {
            match dtype {
                // SAFETY: `ca`, `cb`, and `target` hold `$t`; strides fit `stack` and `[m, k, n]`;
                // `target` does not alias `ca` or `cb`.
                $(DType::$d => unsafe {
                    matmul_raw::<$t>(
                        stack,
                        [m, k, n],
                        (ca.as_ptr().cast(), sa),
                        (cb.as_ptr().cast(), sb),
                        (target.as_ptr().cast(), so),
                    )
                },)*
                _ => unreachable!("is_real checked above"),
            }
        };
    }
    go!(Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64,
        F32 f32, F64 f64);

    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn where_and_clip_work() {
        let cond = arr(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]);
        let a = arr(vec![10i32, 20, 30], &[3]);
        let w = where_dyn(&cond, Arg::Array(&a), Arg::Float(0.5)).unwrap();
        assert_eq!(
            (w.dtype(), w.to_vec::<f64>()),
            (DType::F64, Some(vec![10.0, 0.5, 30.0]))
        );

        let f = arr(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).t();
        let c = clip_dyn(Arg::Array(&f), Arg::Float(1.5), Arg::Float(3.5), None).unwrap();
        assert!(c.is_f_contiguous());
        assert_eq!(c.to_vec::<f32>(), Some(vec![1.5, 3.0, 2.0, 3.5]));

        // In-place clip into `f` (overlapping out).
        clip_dyn(Arg::Array(&f), Arg::Float(2.0), Arg::Float(3.0), Some(&f)).unwrap();
        assert_eq!(f.to_vec::<f32>(), Some(vec![2.0, 3.0, 2.0, 3.0]));
    }

    #[test]
    fn matmul_works_with_out_and_vectors() {
        let a = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        let b = arr(vec![5i64, 6, 7, 8], &[2, 2]);
        let m = matmul_dyn(&a, &b, None).unwrap();
        assert_eq!(
            (m.dtype(), m.to_vec::<i64>()),
            (DType::I64, Some(vec![19, 22, 43, 50]))
        );

        // In-place alias `b @= b`.
        matmul_dyn(&b, &b, Some(&b)).unwrap();
        assert_eq!(b.to_vec::<i64>(), Some(vec![67, 78, 91, 106]));

        // Vector dot (0-d) and matrix-vector (1-d).
        let v = arr(vec![1.0f64, 2.0], &[2]);
        let dot = matmul_dyn(&v, &v, None).unwrap();
        assert_eq!((dot.ndim(), dot.to_vec::<f64>()), (0, Some(vec![5.0])));

        let mat = arr(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]);
        let mv = matmul_dyn(&mat, &v, None).unwrap();
        assert_eq!(
            (mv.shape(), mv.to_vec::<f64>()),
            (&[2][..], Some(vec![5.0, 11.0]))
        );
    }
}
