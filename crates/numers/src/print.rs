//! NumPy's printing of arrays: `repr`, `str` and `array2string` of an [`Array`].
//!
//! A port of `numpy/_core/arrayprint.py` (NumPy 2.x, no legacy modes). Rust's shortest
//! round-trip formatting of `f32` and `f64` stands in for Dragon4's unique digits, and its
//! exact formatting for Dragon4's rounding to a precision.

use std::cell::RefCell;
use std::fmt::{Display, LowerExp};
use std::ops::Div;
use std::str::FromStr;

use crate::array::Array;
use crate::dtype::{DType, Item};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;

/// How floats show their sign: NumPy's `sign` print option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// `'-'`: only negative values have one.
    Minus,
    /// `'+'`: positive values have one too.
    Plus,
    /// `' '`: positive values have a space in its place.
    Space,
}

/// What `precision` means for floats: NumPy's `floatmode` print option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatMode {
    /// Exactly `precision` fractional digits.
    Fixed,
    /// As many digits as each value needs to be told apart; `precision` is ignored.
    Unique,
    /// As in `Unique`, but at most `precision` fractional digits.
    MaxPrec,
    /// As in `MaxPrec`, with the same number of digits for every element.
    MaxPrecEqual,
}

/// NumPy's print options, as `numpy.set_printoptions` takes them. `Default` is NumPy's default.
#[derive(Clone, Debug, PartialEq)]
pub struct PrintOptions {
    pub precision: usize,
    /// Arrays of more elements than this are summarized with `...`.
    pub threshold: usize,
    /// Elements shown at each end of an axis in a summary. At least 1 is used.
    pub edgeitems: usize,
    pub linewidth: usize,
    /// Never switch to scientific notation for small numbers.
    pub suppress: bool,
    pub nanstr: String,
    pub infstr: String,
    pub sign: Sign,
    pub floatmode: FloatMode,
    /// Only `false`, NumPy 2.x printing, is ported: the functions panic if it is `true`.
    pub legacy: bool,
}

impl Default for PrintOptions {
    fn default() -> Self {
        PrintOptions {
            precision: 8,
            threshold: 1000,
            edgeitems: 3,
            linewidth: 75,
            suppress: false,
            nanstr: "nan".into(),
            infstr: "inf".into(),
            sign: Sign::Minus,
            floatmode: FloatMode::MaxPrec,
            legacy: false,
        }
    }
}

thread_local! {
    static PRINT_OPTIONS: RefCell<PrintOptions> = RefCell::new(PrintOptions::default());
}

/// Returns the current thread's [`PrintOptions`].
pub fn get_printoptions() -> PrintOptions {
    PRINT_OPTIONS.with(|o| o.borrow().clone())
}

/// Sets the current thread's [`PrintOptions`], returning the previous options.
pub fn set_printoptions(options: PrintOptions) -> PrintOptions {
    PRINT_OPTIONS.with(|o| std::mem::replace(&mut *o.borrow_mut(), options))
}

/// Runs `f` with `options` active on the current thread, restoring previous options even on panic.
pub fn with_printoptions<R>(options: PrintOptions, f: impl FnOnce() -> R) -> R {
    struct Guard(PrintOptions);
    impl Drop for Guard {
        fn drop(&mut self) {
            let prev = std::mem::take(&mut self.0);
            set_printoptions(prev);
        }
    }
    let _guard = Guard(set_printoptions(options));
    f()
}

/// The elements in brackets, as `numpy.array2string(a, separator=separator, prefix=prefix)`.
/// `prefix` is not printed; its length indents the lines after the first.
///
/// Elements of an opaque dtype print as their bytes, `b'\x00\x01'`, as NumPy prints void.
pub fn array2string(a: &Array, o: &PrintOptions, separator: &str, prefix: &str) -> String {
    format_array(a, o, separator, prefix, o.linewidth as isize)
}

/// `repr(a)`: `array([1, 2])`, with the shape and dtype when NumPy adds them.
pub fn array_repr(a: &Array, o: &PrintOptions) -> String {
    let prefix = "array(";
    let body = format_array(a, o, ", ", prefix, o.linewidth as isize - 1);
    let mut extras = Vec::new();
    if (a.is_empty() && a.shape() != [0]) || a.len() > o.threshold {
        let dims: Vec<_> = a.shape().iter().map(|n| n.to_string()).collect();
        let comma = if dims.len() == 1 { "," } else { "" };
        extras.push(format!("shape=({}{comma})", dims.join(", ")));
    }
    let implied = matches!(
        a.dtype(),
        DType::Bool | DType::I64 | DType::F64 | DType::C128
    );
    if !implied || a.is_empty() {
        let name = match a.dtype() {
            DType::Opaque { size, .. } => format!("'|V{size}'"),
            d => d.name().to_string(),
        };
        extras.push(format!("dtype={name}"));
    }
    if extras.is_empty() {
        return format!("{prefix}{body})");
    }
    let head = format!("{prefix}{body},");
    let extra = extras.join(", ") + ")";
    let last = head[head.rfind('\n').map_or(0, |i| i + 1)..]
        .chars()
        .count();
    let spacer = if last + extra.len() + 1 > o.linewidth {
        format!("\n{}", " ".repeat(prefix.len()))
    } else {
        " ".to_string()
    };
    head + &spacer + &extra
}

/// `str(a)`: the elements in brackets; a 0-d array prints as its scalar, as `str(a[()])`.
pub fn array_str(a: &Array, o: &PrintOptions) -> String {
    if a.ndim() > 0 {
        return array2string(a, o, " ", "");
    }
    match a.dtype() {
        DType::Bool => if gather::<RawBool>(a, &[])[0].0 != 0 {
            "True"
        } else {
            "False"
        }
        .into(),
        DType::F32 => float_str(gather::<f32>(a, &[])[0], Trim::Zero, false),
        DType::F64 => float_str(gather::<f64>(a, &[])[0], Trim::Zero, false),
        DType::C64 => complex_str(gather::<Complex<f32>>(a, &[])[0]),
        DType::C128 => complex_str(gather::<Complex<f64>>(a, &[])[0]),
        // Integer scalars ignore the print options.
        _ => words(a, &[], &PrintOptions::default()).remove(0),
    }
}

fn format_array(a: &Array, o: &PrintOptions, sep: &str, prefix: &str, width: isize) -> String {
    assert!(!o.legacy, "NumPy's legacy printing modes are not ported");
    if a.is_empty() {
        return "[]".into();
    }
    // ponytail: edgeitems 0 is clamped to 1; NumPy then prints "..." and the last element only.
    let edge = o.edgeitems.max(1);
    let cut: Vec<bool> = a
        .shape()
        .iter()
        .map(|&n| a.len() > o.threshold && n > 2 * edge)
        .collect();
    let shown: Vec<Vec<usize>> = a
        .shape()
        .iter()
        .zip(&cut)
        .map(|(&n, &c)| {
            if c {
                (0..edge).chain(n - edge..n).collect()
            } else {
                (0..n).collect()
            }
        })
        .collect();
    let layout = Layout {
        words: words(a, &shown, o),
        grid: shown.iter().map(Vec::len).collect(),
        cut,
        edge,
        sep,
    };
    let hanging = " ".repeat(1 + prefix.chars().count());
    layout.recurse(0, 0, &hanging, width)
}

/// The shown elements, formatted, in row-major order: `shown` lists the indices on each axis.
fn words(a: &Array, shown: &[Vec<usize>], o: &PrintOptions) -> Vec<String> {
    let ints = |v: Vec<i128>| int_words(&v, o.sign);
    match a.dtype() {
        DType::Bool => {
            let t = if a.ndim() == 0 { "True" } else { " True" };
            let v = gather::<RawBool>(a, shown);
            v.iter()
                .map(|b| if b.0 != 0 { t } else { "False" }.into())
                .collect()
        }
        DType::I8 => ints(gather::<i8>(a, shown).into_iter().map(i128::from).collect()),
        DType::U8 => ints(gather::<u8>(a, shown).into_iter().map(i128::from).collect()),
        DType::I16 => ints(
            gather::<i16>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::U16 => ints(
            gather::<u16>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::I32 => ints(
            gather::<i32>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::U32 => ints(
            gather::<u32>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::I64 => ints(
            gather::<i64>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::U64 => ints(
            gather::<u64>(a, shown)
                .into_iter()
                .map(i128::from)
                .collect(),
        ),
        DType::F32 => float_words(&gather::<f32>(a, shown), o),
        DType::F64 => float_words(&gather::<f64>(a, shown), o),
        DType::C64 => complex_words(&gather::<Complex<f32>>(a, shown), o),
        DType::C128 => complex_words(&gather::<Complex<f64>>(a, shown), o),
        DType::Opaque { size, .. } => offsets(a, shown)
            .into_iter()
            .map(|off| {
                // SAFETY: Array::new checked that every element, all `size` bytes, is inside.
                let bytes = unsafe { std::slice::from_raw_parts(a.as_ptr().offset(off), size) };
                let hex: String = bytes.iter().map(|b| format!("\\x{b:02X}")).collect();
                format!("b'{hex}'")
            })
            .collect(),
    }
}

/// Byte offsets of the shown elements in row-major order.
fn offsets(a: &Array, shown: &[Vec<usize>]) -> Vec<isize> {
    let mut out = vec![0isize];
    for (list, &stride) in shown.iter().zip(a.strides()) {
        out = out
            .iter()
            .flat_map(|&o| list.iter().map(move |&i| o + i as isize * stride))
            .collect();
    }
    out
}

fn gather<T: Item>(a: &Array, shown: &[Vec<usize>]) -> Vec<T> {
    assert_eq!(a.dtype(), T::DTYPE);
    let p = a.as_ptr();
    // SAFETY: the dtype is T's, and Array::new checked that every element is inside its
    // storage and aligned for T.
    offsets(a, shown)
        .into_iter()
        .map(|off| unsafe { p.offset(off).cast::<T>().read() })
        .collect()
}

struct Layout<'a> {
    words: Vec<String>,
    /// Shown elements on each axis.
    grid: Vec<usize>,
    /// Which axes are summarized, with `edge` elements at each end.
    cut: Vec<bool>,
    edge: usize,
    sep: &'a str,
}

impl Layout<'_> {
    /// `_formatArray`'s `recurser` on the elements below `base`, the flat index of the shown
    /// grid up to `axis`.
    fn recurse(&self, axis: usize, base: usize, hanging: &str, width: isize) -> String {
        let ndim = self.grid.len();
        if axis == ndim {
            return self.words[base].clone();
        }
        let next_hanging = format!("{hanging} ");
        let n = self.grid[axis];
        let summary = |i: usize| self.cut[axis] && i == self.edge;
        let item = |i: usize| self.recurse(axis + 1, base * n + i, &next_hanging, width - 1);
        let mut s = String::new();
        if axis + 1 == ndim {
            let sep_len = self.sep.trim_end().chars().count().max(1) as isize;
            let elem_width = width - sep_len;
            let mut line = hanging.to_string();
            for i in 0..n {
                if summary(i) {
                    extend_line(&mut s, &mut line, "...", elem_width, hanging);
                    line += self.sep;
                }
                extend_line(&mut s, &mut line, &item(i), elem_width, hanging);
                if i + 1 < n {
                    line += self.sep;
                }
            }
            s += &line;
        } else {
            let line_sep = self.sep.trim_end().to_string() + &"\n".repeat(ndim - axis - 1);
            for i in 0..n {
                if summary(i) {
                    s += hanging;
                    s += "...";
                    s += &line_sep;
                }
                s += hanging;
                s += &item(i);
                if i + 1 < n {
                    s += &line_sep;
                }
            }
        }
        format!("[{}]", &s[hanging.len()..])
    }
}

/// Appends `word` to `line`, first moving `line` to `s` if the word would go past `width`.
fn extend_line(s: &mut String, line: &mut String, word: &str, width: isize, prefix: &str) {
    let len = line.chars().count();
    if (len + word.chars().count()) as isize > width && len > prefix.len() {
        *s += line.trim_end();
        s.push('\n');
        *line = prefix.to_string();
    }
    *line += word;
}

/// `IntegerFormat`: right-aligned to a common width.
fn int_words(v: &[i128], sign: Sign) -> Vec<String> {
    let (max, min) = (*v.iter().max().unwrap(), *v.iter().min().unwrap());
    let sign = if sign == Sign::Space && min < 0 {
        Sign::Minus
    } else {
        sign
    };
    let mut width = max.to_string().len() + usize::from(max >= 0 && sign != Sign::Minus);
    width = width.max(min.to_string().len());
    v.iter()
        .map(|&x| {
            let s = match sign {
                Sign::Plus if x >= 0 => format!("+{x}"),
                Sign::Space if x >= 0 => format!(" {x}"),
                _ => x.to_string(),
            };
            format!("{s:>width$}")
        })
        .collect()
}

fn float_words<F: Real>(v: &[F], o: &PrintOptions) -> Vec<String> {
    let f = FloatFormat::new(v, o, o.sign);
    v.iter().map(|&x| f.format(x)).collect()
}

/// `ComplexFloatingFormat`: the real and imaginary parts are aligned separately.
fn complex_words<F: Real>(v: &[Complex<F>], o: &PrintOptions) -> Vec<String> {
    let re: Vec<F> = v.iter().map(|z| z.re).collect();
    let im: Vec<F> = v.iter().map(|z| z.im).collect();
    let (fr, fi) = (
        FloatFormat::new(&re, o, o.sign),
        FloatFormat::new(&im, o, Sign::Plus),
    );
    v.iter()
        .map(|z| {
            let i = fi.format(z.im);
            let end = i.trim_end().len();
            format!("{}{}j{}", fr.format(z.re), &i[..end], &i[end..])
        })
        .collect()
}

fn longest(v: impl Iterator<Item = usize>) -> usize {
    v.max().unwrap_or(0)
}

/// Dragon4's trim modes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trim {
    /// `'k'`: keep trailing zeros.
    Keep,
    /// `'.'`: trim them, keep the point: `1.`.
    Dot,
    /// `'0'`: trim them, keep a zero after the point: `1.0`.
    Zero,
    /// `'-'`: trim them and the point: `1`.
    DotZeros,
}

/// `f32` or `f64`.
trait Real: Copy + PartialOrd + Display + LowerExp + FromStr + Div<Output = Self> + Into<f64> {
    /// From this on arrays print in scientific notation: `10**min(8, finfo.precision)`.
    const SCI_ARRAY: f64;
    /// From this on scalars print in scientific notation.
    const SCI_SCALAR: f64;
    fn of(x: f64) -> Self;
    fn abs(self) -> Self;
}

impl Real for f32 {
    const SCI_ARRAY: f64 = 1e6;
    const SCI_SCALAR: f64 = 1e6;
    fn of(x: f64) -> Self {
        x as f32
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
}

impl Real for f64 {
    const SCI_ARRAY: f64 = 1e8;
    const SCI_SCALAR: f64 = 1e16;
    fn of(x: f64) -> Self {
        x
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

/// `FloatingFormat`: one layout for all the elements of an array.
struct FloatFormat<'a> {
    exp: bool,
    precision: Option<usize>,
    min_digits: usize,
    unique: bool,
    trim: Trim,
    plus: bool,
    pad_left: usize,
    pad_right: usize,
    exp_size: usize,
    nanstr: &'a str,
    infstr: &'a str,
}

impl<'a> FloatFormat<'a> {
    fn new<F: Real>(data: &[F], o: &'a PrintOptions, sign: Sign) -> Self {
        let fixed = o.floatmode == FloatMode::Fixed;
        let finite: Vec<F> = data
            .iter()
            .copied()
            .filter(|&x| x.into().is_finite())
            .collect();
        let nonzero = finite.iter().map(|x| x.abs()).filter(|&x| x.into() != 0.0);
        let max = nonzero.clone().reduce(|a, b| if b > a { b } else { a });
        let min = nonzero.reduce(|a, b| if b < a { b } else { a });
        // Compared in the array's own type, as NumPy does.
        let exp = max.zip(min).is_some_and(|(max, min)| {
            max >= F::of(F::SCI_ARRAY)
                || (!o.suppress && (min < F::of(1e-4) || max / min > F::of(1000.0)))
        });
        let mut f = FloatFormat {
            exp,
            precision: (o.floatmode != FloatMode::Unique).then_some(o.precision),
            min_digits: 0,
            unique: !fixed,
            trim: if fixed { Trim::Keep } else { Trim::Dot },
            plus: sign == Sign::Plus,
            pad_left: 0,
            pad_right: 0,
            exp_size: 0,
            nanstr: &o.nanstr,
            infstr: &o.infstr,
        };
        if finite.is_empty() {
            f.unique = true;
            f.trim = Trim::Dot;
        } else if exp {
            let strs: Vec<String> = finite.iter().map(|&x| f.format(x)).collect();
            let parts: Vec<(&str, &str, &str)> = strs
                .iter()
                .map(|s| {
                    let (mant, exp) = s.split_once('e').unwrap();
                    let (int, frac) = mant.split_once('.').unwrap();
                    (int, frac, exp)
                })
                .collect();
            f.exp_size = longest(parts.iter().map(|p| p.2.len())) - 1;
            f.trim = Trim::Keep;
            let precision = longest(parts.iter().map(|p| p.1.len()));
            f.precision = Some(precision);
            f.min_digits = precision;
            f.pad_left = longest(parts.iter().map(|p| p.0.len()));
            f.pad_right = f.exp_size + 2 + precision;
        } else {
            let strs: Vec<String> = finite.iter().map(|&x| f.format(x)).collect();
            let parts: Vec<(&str, &str)> =
                strs.iter().map(|s| s.split_once('.').unwrap()).collect();
            f.pad_left = longest(parts.iter().map(|p| p.0.len()));
            f.pad_right = longest(parts.iter().map(|p| p.1.len()));
            if matches!(o.floatmode, FloatMode::Fixed | FloatMode::MaxPrecEqual) {
                f.precision = Some(f.pad_right);
                f.min_digits = f.pad_right;
                f.trim = Trim::Keep;
            }
        }
        if sign == Sign::Space && !finite.iter().any(|&x| x.into().is_sign_negative()) {
            f.pad_left += 1;
        }
        if finite.len() != data.len() {
            let neginf = sign != Sign::Minus || data.iter().any(|&x| x.into() == f64::NEG_INFINITY);
            let offset = f.pad_right + 1;
            let nan = o.nanstr.chars().count();
            let inf = o.infstr.chars().count() + usize::from(neginf);
            f.pad_left = f
                .pad_left
                .max(nan.saturating_sub(offset))
                .max(inf.saturating_sub(offset));
        }
        f
    }

    fn format<F: Real>(&self, x: F) -> String {
        let v: f64 = x.into();
        if !v.is_finite() {
            let s = if v.is_nan() {
                format!("{}{}", if self.plus { "+" } else { "" }, self.nanstr)
            } else {
                let sign = if v < 0.0 {
                    "-"
                } else if self.plus {
                    "+"
                } else {
                    ""
                };
                format!("{sign}{}", self.infstr)
            };
            let width = self.pad_left + self.pad_right + 1;
            let pad = width.saturating_sub(s.chars().count());
            return " ".repeat(pad) + &s;
        }
        let digits = Digits::new(x, self.exp, self.precision, self.min_digits, self.unique);
        digits.render(
            self.trim,
            self.plus,
            self.pad_left,
            self.pad_right,
            self.exp_size,
        )
    }
}

/// The digits of a finite float, as Dragon4 makes them.
struct Digits {
    negative: bool,
    int: String,
    frac: String,
    /// The power of ten, in scientific notation.
    exp: Option<i32>,
}

impl Digits {
    /// Unique: the shortest digits that round-trip, rounded to `precision` fractional digits if
    /// longer, or more exact digits if shorter than `min_digits`. Otherwise exactly `precision`
    /// fractional digits.
    fn new<F: Real>(
        x: F,
        sci: bool,
        precision: Option<usize>,
        min_digits: usize,
        unique: bool,
    ) -> Self {
        let exact = |p: usize| {
            Digits::parse(&if sci {
                format!("{x:.p$e}")
            } else {
                format!("{x:.p$}")
            })
        };
        let mut d = match precision {
            Some(p) if !unique => return exact(p),
            _ => {
                // Of two shortest candidates equally near, Rust's shortest formatting may take
                // either, Dragon4 the even one: round the exact value to that many digits, if that
                // still reads back as `x` (next to a power of two it may not).
                let shortest = format!("{x:e}");
                let n = shortest.split('e').next().unwrap();
                let n = n.bytes().filter(u8::is_ascii_digit).count();
                let even = format!("{x:.*e}", n - 1);
                let back = even.parse::<F>().is_ok_and(|y| y == x);
                let d = Digits::parse(if back { &even } else { &shortest });
                if sci { d } else { d.positional() }
            }
        };
        if let Some(p) = precision.filter(|&p| d.frac.len() > p) {
            // Rounded from the exact value, not from the shortest digits.
            d = exact(p);
            d.frac.truncate(d.frac.trim_end_matches('0').len());
        }
        if d.frac.len() < min_digits {
            d = exact(min_digits);
        }
        d
    }

    /// Rust's formatting of a float, `-1.5` or `1.5e-7`.
    fn parse(s: &str) -> Self {
        let negative = s.starts_with('-');
        let s = s.trim_start_matches('-');
        let (mant, exp) = match s.split_once('e') {
            Some((m, e)) => (m, Some(e.parse().unwrap())),
            None => (s, None),
        };
        let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
        Digits {
            negative,
            int: int.into(),
            frac: frac.into(),
            exp,
        }
    }

    /// The same digits without an exponent.
    fn positional(self) -> Self {
        let e = self.exp.unwrap();
        let digits = self.int + &self.frac;
        let (int, frac) = if e < 0 {
            (
                "0".to_string(),
                "0".repeat(e.unsigned_abs() as usize - 1) + &digits,
            )
        } else {
            let point = e as usize + 1;
            if digits.len() <= point {
                (
                    digits.clone() + &"0".repeat(point - digits.len()),
                    String::new(),
                )
            } else {
                (digits[..point].to_string(), digits[point..].to_string())
            }
        };
        Digits {
            int,
            frac,
            exp: None,
            ..self
        }
    }

    fn render(
        mut self,
        trim: Trim,
        plus: bool,
        pad_left: usize,
        pad_right: usize,
        exp_digits: usize,
    ) -> String {
        if trim != Trim::Keep {
            self.frac.truncate(self.frac.trim_end_matches('0').len());
            if trim == Trim::Zero && self.frac.is_empty() {
                self.frac.push('0');
            }
        }
        let sign = if self.negative {
            "-"
        } else if plus {
            "+"
        } else {
            ""
        };
        let int = format!("{sign}{}", self.int);
        let mut out = format!("{int:>pad_left$}");
        if !(trim == Trim::DotZeros && self.frac.is_empty()) {
            out.push('.');
        }
        match self.exp {
            Some(e) => {
                out += &self.frac;
                let width = exp_digits.max(2);
                out += &format!(
                    "e{}{:0width$}",
                    if e < 0 { '-' } else { '+' },
                    e.unsigned_abs()
                );
            }
            None => out += &format!("{:<pad_right$}", self.frac),
        }
        out
    }
}

/// `str` of a float scalar.
fn float_str<F: Real>(x: F, trim: Trim, plus: bool) -> String {
    let v: f64 = x.into();
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.into();
    }
    let sci = v != 0.0 && !(1e-4..F::SCI_SCALAR).contains(&v.abs());
    let trim = if sci { Trim::DotZeros } else { trim };
    Digits::new(x, sci, None, 0, true).render(trim, plus, 0, 0, 0)
}

/// `str` of a complex scalar: `(1+2j)`, or `2j` if the real part is `+0`.
fn complex_str<F: Real>(z: Complex<F>) -> String {
    let (re, im): (f64, f64) = (z.re.into(), z.im.into());
    if re == 0.0 && !re.is_sign_negative() {
        return float_str(z.im, Trim::DotZeros, false) + "j";
    }
    let r = float_str(z.re, Trim::DotZeros, false);
    let i = match im {
        _ if im.is_nan() => "+nan".into(),
        f64::INFINITY => "+inf".into(),
        _ => float_str(z.im, Trim::DotZeros, true),
    };
    format!("({r}{i}j)")
}
