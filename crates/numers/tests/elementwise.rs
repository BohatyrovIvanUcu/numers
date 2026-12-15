use numers::raw::axis_order;
use numers::*;

fn arr<T>(data: Vec<T>, shape: &[usize]) -> Array<T> {
    Array::from_vec(data, shape).unwrap()
}

#[test]
fn broadcasts() {
    let c = &arr(vec![1, 2, 3, 4, 5, 6], &[2, 3]) + &arr(vec![10, 20, 30], &[3]);
    assert_eq!(
        (c.shape(), c.as_slice()),
        (&[2, 3][..], &[11, 22, 33, 14, 25, 36][..])
    );
    let c = &arr(vec![10, 20], &[2, 1]) + &arr(vec![1, 2, 3], &[1, 3]);
    assert_eq!(
        (c.shape(), c.as_slice()),
        (&[2, 3][..], &[11, 12, 13, 21, 22, 23][..])
    );
    let c = &arr(vec![5], &[]) + &arr(vec![6], &[]);
    assert_eq!((c.shape(), c.as_slice()), (&[][..], &[11][..]));
}

#[test]
fn strided_inputs() {
    let a = arr(vec![1, 2, 3, 4, 5, 6], &[2, 3]);
    let b = arr(vec![10, 20, 30, 40, 50, 60], &[3, 2]);
    let c = add(&a.view().t(), &b.view()).unwrap();
    assert_eq!(c.as_slice(), &[11, 24, 32, 45, 53, 66]);
    assert_eq!(a.view().t().get(&[2, 1]), Some(&6));
    assert_eq!(a.view().get(&[2, 0]), None);

    // Every second element, backwards.
    let data = [0, 1, 2, 3, 4, 5];
    let back = unsafe { View::from_raw_parts(data.as_ptr().add(4), &[3], &[-2]).unwrap() };
    assert_eq!(add(&back, &back).unwrap().as_slice(), &[8, 4, 0]);
}

#[test]
fn three_dims_match_a_naive_loop() {
    let a = arr((0..24).collect(), &[2, 3, 4]);
    let b = arr((0..24).map(|x| x * 100).collect(), &[4, 3, 2]);
    let c = add(&a.view(), &b.view().t()).unwrap();
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                let want = a.view().get(&[i, j, k]).unwrap() + b.view().get(&[k, j, i]).unwrap();
                assert_eq!(c.view().get(&[i, j, k]), Some(&want));
            }
        }
    }
}

#[test]
fn empty_and_errors() {
    let e = arr(Vec::<f64>::new(), &[0, 3]);
    assert_eq!((&e + &arr(vec![1.0; 3], &[3])).shape(), &[0, 3]);
    let bad = add(
        &arr(vec![1, 2], &[2]).view(),
        &arr(vec![1, 2, 3], &[3]).view(),
    );
    assert_eq!(bad.unwrap_err(), Error::ShapeMismatch);
    assert_eq!(
        Array::<u8>::zeros(&[1; 9]).unwrap_err(),
        Error::TooManyDims(9)
    );
    assert!(Array::<u8>::zeros(&[usize::MAX, 2]).is_err());
}

#[test]
fn numpy_arithmetic() {
    assert_eq!(
        (&arr(vec![250u8], &[1]) + &arr(vec![10], &[1])).as_slice(),
        &[4]
    );
    assert_eq!(
        (&arr(vec![i64::MAX], &[1]) + &arr(vec![1], &[1])).as_slice(),
        &[i64::MIN]
    );
    let t = &arr(vec![true, false, true], &[3]) + &arr(vec![true, false, false], &[3]);
    assert_eq!(t.as_slice(), &[true, false, true]);
}

#[test]
fn order_follows_memory() {
    assert_eq!(axis_order(2, &[&[3, 1]])[..2], [0, 1]);
    assert_eq!(axis_order(2, &[&[1, 3]])[..2], [1, 0]);
    assert_eq!(axis_order(2, &[&[1, 3], &[3, 1]])[..2], [0, 1]); // a tie keeps C order
}

#[test]
fn integer_division_rounds_down() {
    let a = arr(vec![7, -7, 7, -7, i32::MIN, 5], &[6]);
    let b = arr(vec![2, 2, -2, -2, -1, 0], &[6]);
    let (q, r) = (floor_divide(&a, &b).unwrap(), remainder(&a, &b).unwrap());
    assert_eq!(q.as_slice(), &[3, -4, -4, 3, i32::MIN, 0]);
    assert_eq!(r.as_slice(), &[1, 1, -1, -1, 0, 0]);
    let a = arr(vec![7.5, -7.5, 1.0], &[3]);
    let b = arr(vec![2.0, 2.0, 0.0], &[3]);
    assert_eq!(
        floor_divide(&a, &b).unwrap().as_slice(),
        &[3.0, -4.0, f64::INFINITY]
    );
    assert_eq!((&a % &b).as_slice()[..2], [1.5, 0.5]);
}

#[test]
fn powers_and_shifts() {
    let a = arr(vec![3i8, -2, -1, 2, 1], &[5]);
    let e = arr(vec![4i8, 3, -3, -1, -5], &[5]);
    assert_eq!(power(&a, &e).unwrap().as_slice(), &[81, -8, -1, 0, 1]);
    let a = arr(vec![1i8, -1, -128, 5], &[4]);
    let n = arr(vec![7i8, 8, 100, -1], &[4]);
    assert_eq!(left_shift(&a, &n).unwrap().as_slice(), &[-128, 0, 0, 0]);
    assert_eq!(right_shift(&a, &n).unwrap().as_slice(), &[0, -1, -1, 0]);
    let a = arr(vec![255u8], &[1]);
    assert_eq!(
        right_shift(&a, &arr(vec![8], &[1])).unwrap().as_slice(),
        &[0]
    );
}

#[test]
fn nan_and_signs() {
    let a = arr(vec![f64::NAN, 1.0, -0.0, -3.0], &[4]);
    let b = arr(vec![2.0, f64::NAN, 1.0, 2.0], &[4]);
    assert!(
        maximum(&a, &b).unwrap().as_slice()[..2]
            .iter()
            .all(|x| x.is_nan())
    );
    assert_eq!(fmin(&a, &b).unwrap().as_slice(), &[2.0, 1.0, -0.0, -3.0]);
    assert!(a.sign().as_slice()[0].is_nan());
    assert_eq!(a.sign().as_slice()[1..], [1.0, 0.0, -1.0]);
    assert_eq!(a.isnan().as_slice(), &[true, false, false, false]);
    assert_eq!(a.signbit().as_slice()[2..], [true, true]);
    assert_eq!(
        arr(vec![i8::MIN, -3], &[2]).absolute().as_slice(),
        &[i8::MIN, 3]
    );
}

#[test]
fn operators_take_arrays_and_scalars() {
    let a = arr(vec![1.0, 2.0, 3.0], &[3]);
    let b = arr(vec![4.0, 5.0, 6.0], &[3]);
    let c = 1.0_f64 - &a * 2.0 + &b / &a;
    assert_eq!(c.as_slice(), &[3.0, -0.5, -3.0]);
    assert_eq!((-&a).as_slice(), &[-1.0, -2.0, -3.0]);
    let mut c = arr(vec![0.0; 6], &[2, 3]);
    c += &a;
    c *= 2.0;
    c -= &b;
    assert_eq!(c.as_slice(), &[-2.0, -1.0, 0.0, -2.0, -1.0, 0.0]);
    let m = &less(&a, &b).unwrap() & &a.isfinite();
    assert_eq!((!m).as_slice(), &[false; 3]);
    assert_eq!(a.view().sqrt().as_slice(), a.sqrt().as_slice());
}

#[test]
#[should_panic(expected = "cannot be broadcast together: [2] and [3]")]
fn operator_panics() {
    let _ = arr(vec![1, 2], &[2]) + arr(vec![1, 2, 3], &[3]);
}

#[test]
#[should_panic(expected = "cannot be broadcast together: [3] and [2, 3]")]
fn assignment_never_grows_the_left_side() {
    let mut a = arr(vec![1, 2, 3], &[3]);
    a += &arr(vec![0; 6], &[2, 3]);
}
