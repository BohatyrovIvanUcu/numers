use rumpy::raw::axis_order;
use rumpy::{Array, Error, View, add};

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
    let back = unsafe { View::from_raw_parts(&data[4], &[3], &[-2]).unwrap() };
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
