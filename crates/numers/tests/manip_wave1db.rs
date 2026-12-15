//! Targeted unit tests for Wave 1d-b manipulation kernels in `crates/numers/src/manip.rs`.

use numers::raw::{
    diagonal_layout, fill_diagonal_raw, packbits_raw, pad_raw, put_along_axis_raw,
    ravel_multi_index_raw, resize_raw, take_along_axis_raw, trim_bounds, unpackbits_raw,
    unravel_index_raw,
};
use numers::{BitOrder, IndexMode, PadMode};

#[test]
fn pad_modes_and_resize() {
    let src = [10i32, 20, 30];
    let mut out = [0i32; 7];
    let c0 = 99i32;
    let c1 = -1i32;
    unsafe {
        pad_raw(
            &[3],
            src.as_ptr().cast(),
            &[1],
            &[(2, 2)],
            &[7],
            out.as_mut_ptr().cast(),
            PadMode::Constant,
            &[(
                &c0 as *const i32 as *const u8,
                &c1 as *const i32 as *const u8,
            )],
            4,
        );
    }
    assert_eq!(out, [99, 99, 10, 20, 30, -1, -1]);

    unsafe {
        pad_raw(
            &[3],
            src.as_ptr().cast(),
            &[1],
            &[(2, 2)],
            &[7],
            out.as_mut_ptr().cast(),
            PadMode::Reflect,
            &[(
                &c0 as *const i32 as *const u8,
                &c1 as *const i32 as *const u8,
            )],
            4,
        );
    }
    assert_eq!(out, [30, 20, 10, 20, 30, 20, 10]);

    unsafe {
        pad_raw(
            &[3],
            src.as_ptr().cast(),
            &[1],
            &[(2, 2)],
            &[7],
            out.as_mut_ptr().cast(),
            PadMode::Symmetric,
            &[(
                &c0 as *const i32 as *const u8,
                &c1 as *const i32 as *const u8,
            )],
            4,
        );
    }
    assert_eq!(out, [20, 10, 10, 20, 30, 30, 20]);

    let mut resized = [0i32; 8];
    unsafe {
        resize_raw(
            &[3],
            src.as_ptr().cast(),
            &[1],
            resized.as_mut_ptr().cast(),
            8,
            4,
        );
    }
    assert_eq!(resized, [10, 20, 30, 10, 20, 30, 10, 20]);
}

#[test]
fn trim_diagonal_and_indices() {
    let grid = [0i32, 0, 0, 0, 5, 0, 0, 0, 0];
    let bounds = unsafe { trim_bounds(&[3, 3], (grid.as_ptr(), &[3, 1]), &[0, 1], true, true) };
    assert_eq!(bounds, vec![(1, 2), (1, 2)]);

    let (sh, st, off) = diagonal_layout(&[3, 4], &[16, 4], 1, 0, 1).unwrap();
    assert_eq!(sh, vec![3]);
    assert_eq!(st, vec![20]);
    assert_eq!(off, 4);

    let mut mat = [0i32; 9];
    let vals = [7i32, 8];
    unsafe {
        fill_diagonal_raw(
            &[3, 3],
            mat.as_mut_ptr().cast(),
            &[12, 4],
            vals.as_ptr().cast(),
            2,
            4,
            false,
        );
    }
    assert_eq!(mat, [7, 0, 0, 0, 8, 0, 0, 0, 7]);

    let c0 = [3i64, 6, 2];
    let c1 = [4i64, 1, -1];
    let mut raveled = [0i64; 3];
    ravel_multi_index_raw(&[&c0, &c1], &[7, 6], IndexMode::Clip, false, &mut raveled).unwrap();
    assert_eq!(raveled, [22, 37, 12]);

    let mut cols = vec![Vec::new(), Vec::new()];
    unravel_index_raw(&[22, 37, 12], &[7, 6], false, &mut cols).unwrap();
    assert_eq!(cols, vec![vec![3, 6, 2], vec![4, 1, 0]]);
}

#[test]
fn along_axis_and_packbits() {
    let mut a = [10i32, 20, 30, 40, 50, 60];
    let idx = [2i64, -1, 0, 1];
    let mut out = [0i32; 4];
    let ok = unsafe {
        take_along_axis_raw(
            &[2, 2],
            1,
            3,
            (a.as_ptr().cast(), &[3, 1]),
            (idx.as_ptr(), &[2, 1]),
            out.as_mut_ptr().cast(),
            4,
        )
    };
    assert!(ok);
    assert_eq!(out, [30, 30, 40, 50]);

    let vals = [1i32, 2, 3, 4];
    let ok = unsafe {
        put_along_axis_raw(
            &[2, 2],
            1,
            3,
            (a.as_mut_ptr().cast(), &[3, 1]),
            (idx.as_ptr(), &[2, 1]),
            (vals.as_ptr().cast(), &[2, 1]),
            4,
        )
    };
    assert!(ok);
    assert_eq!(a, [10, 20, 2, 3, 4, 60]);

    let bits = [1u8, 0, 1, 0, 1, 0, 1, 0, 1];
    let mut packed = [0u8; 2];
    unsafe {
        packbits_raw(
            &[9],
            0,
            (bits.as_ptr(), &[1]),
            (packed.as_mut_ptr(), &[1]),
            BitOrder::Big,
        )
    };
    assert_eq!(packed, [0b10101010, 0b10000000]);

    let mut unpacked = [0u8; 9];
    unsafe {
        unpackbits_raw(
            &[2],
            0,
            (packed.as_ptr(), &[1]),
            9,
            (unpacked.as_mut_ptr(), &[1]),
            BitOrder::Big,
        )
    };
    assert_eq!(unpacked, bits);
}
