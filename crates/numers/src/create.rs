//! New arrays from nothing but a few numbers.

use crate::{Array, Cast, Element, Error, Float, Number, Reduce, Result};

impl<T: Element> Array<T> {
    /// An array of copies of `value`.
    pub fn full(shape: &[usize], value: T) -> Result<Self> {
        let mut a = Self::zeros(shape)?;
        a.as_mut_slice().fill(value);
        Ok(a)
    }

    /// An array of ones (`true` for `bool`).
    pub fn ones(shape: &[usize]) -> Result<Self>
    where
        bool: Cast<T>,
    {
        Self::full(shape, true.cast())
    }

    /// The identity matrix with `n` rows.
    ///
    /// ```
    /// # use numers::Array;
    /// assert_eq!(Array::<f64>::eye(2)?.as_slice(), &[1.0, 0.0, 0.0, 1.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn eye(n: usize) -> Result<Self>
    where
        bool: Cast<T>,
    {
        let mut a = Self::zeros(&[n, n])?;
        a.as_mut_slice()
            .iter_mut()
            .step_by(n + 1)
            .for_each(|x| *x = true.cast());
        Ok(a)
    }
}

impl<T: Number + Reduce + Cast<f64>> Array<T>
where
    i64: Cast<T>,
{
    /// The numbers from `start` up to, but without, `stop`.
    ///
    /// With a step that is not exact, such as 0.1, rounding may add one element; use
    /// [`Array::linspace`] if the number of elements matters.
    ///
    /// ```
    /// # use numers::{Array, Error};
    /// assert_eq!(Array::arange(5, 0, -2)?.as_slice(), &[5, 3, 1]);
    /// assert_eq!(Array::arange(0.0, 1.0, 0.25)?.as_slice(), &[0.0, 0.25, 0.5, 0.75]);
    /// assert_eq!(Array::arange(0, 5, 0).unwrap_err(), Error::ZeroStep);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn arange(start: T, stop: T, step: T) -> Result<Self> {
        let zero = T::default();
        if step == zero {
            return Err(Error::ZeroStep);
        }
        let mut data = Vec::new();
        if T::FLOAT {
            let length = |x: T| Cast::<f64>::cast(x);
            let n = ((length(stop) - length(start)) / length(step)).ceil();
            if !n.is_finite() {
                return Err(Error::LengthMismatch {
                    data: 0,
                    shape: usize::MAX,
                });
            }
            // NumPy's formula: the step is what the first two elements really differ by.
            let delta = start.add(step).subtract(start);
            data.extend((0..n as i64).map(|i| match i {
                1 => start.add(step),
                _ => start.add(i.cast().multiply(delta)),
            }));
        } else {
            let mut x = start;
            while if step > zero { x < stop } else { x > stop } {
                data.push(x);
                let next = x.add(step);
                if (next > x) != (step > zero) {
                    break; // wrapped around
                }
                x = next;
            }
        }
        let n = data.len();
        Self::from_vec(data, &[n])
    }
}

impl<T: Float + Cast<f64>> Array<T>
where
    f64: Cast<T>,
{
    /// `n` evenly spaced numbers from `start` to `stop`, both included.
    ///
    /// ```
    /// # use numers::Array;
    /// assert_eq!(Array::linspace(0.0, 1.0, 5)?.as_slice(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn linspace(start: T, stop: T, n: usize) -> Result<Self> {
        let (a, b): (f64, f64) = (start.cast(), stop.cast());
        let (parts, delta) = (n.saturating_sub(1) as f64, b - a);
        let step = delta / parts;
        let data = (0..n).map(|i| match i {
            0 => start,
            _ if i == n - 1 => stop,
            // As in NumPy, for steps that are too small for a float.
            _ if step == 0.0 => Cast::cast(i as f64 / parts * delta + a),
            _ => Cast::cast(i as f64 * step + a),
        });
        Self::from_vec(data.collect(), &[n])
    }
}
