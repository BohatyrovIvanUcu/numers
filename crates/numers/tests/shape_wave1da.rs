use numers::{Array, broadcast_shapes, dstack, hstack, stack, vstack};

#[test]
fn views_and_split() {
    let a = Array::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    assert_eq!(
        a.swapaxes(0, 1).unwrap().to_array().as_slice(),
        &[1, 4, 2, 5, 3, 6]
    );
    assert_eq!(
        a.flip(1).unwrap().to_array().as_slice(),
        &[3, 2, 1, 6, 5, 4]
    );
    assert_eq!(
        a.rot90(1, (0, 1)).unwrap().to_array().as_slice(),
        &[3, 6, 2, 5, 1, 4]
    );

    let b = a.expand_dims(0).unwrap().to_array();
    assert_eq!(b.shape(), &[1, 2, 3]);
    assert_eq!(b.squeeze().shape(), &[2, 3]);
    assert_eq!(a.transpose_ravel(), vec![1, 4, 2, 5, 3, 6]);

    let parts = a.view().split(3, 1).unwrap();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[1].to_array().as_slice(), &[2, 5]);
}

trait Helpers {
    fn transpose_ravel(&self) -> Vec<i32>;
}
impl Helpers for Array<i32> {
    fn transpose_ravel(&self) -> Vec<i32> {
        self.view().t().ravel().into_vec()
    }
}

#[test]
fn join_roll_repeat_tile_and_broadcast() {
    let a = Array::from_vec(vec![1, 2, 3], &[3]).unwrap();
    let b = Array::from_vec(vec![4, 5, 6], &[3]).unwrap();
    assert_eq!(vstack(&[&a, &b]).unwrap().shape(), &[2, 3]);
    assert_eq!(hstack(&[&a, &b]).unwrap().as_slice(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(dstack(&[&a, &b]).unwrap().shape(), &[1, 3, 2]);
    assert_eq!(stack(&[&a, &b], 1).unwrap().as_slice(), &[1, 4, 2, 5, 3, 6]);

    assert_eq!(a.roll(1, 0).unwrap().as_slice(), &[3, 1, 2]);
    assert_eq!(a.repeat(2, 0).unwrap().as_slice(), &[1, 1, 2, 2, 3, 3]);
    assert_eq!(a.tile(&[2, 2]).unwrap().shape(), &[2, 6]);
    assert_eq!(
        broadcast_shapes(&[&[2, 1][..], &[1, 3][..], &[3][..]]).unwrap(),
        vec![2, 3]
    );
}
