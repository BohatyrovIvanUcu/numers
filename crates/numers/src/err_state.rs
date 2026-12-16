//! Pure-Rust thread-local floating-point error handling (`errstate`, `seterr`, `geterr`).

use std::cell::{Cell, RefCell};
use std::fmt;

use crate::error::{Error, Result};

/// Bitflags representing floating-point exception categories, matching NumPy's `divide`,
/// `over`, `under`, and `invalid`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FpFlags(u8);

impl FpFlags {
    pub const NONE: FpFlags = FpFlags(0);
    pub const DIVIDE: FpFlags = FpFlags(1 << 0);
    pub const OVER: FpFlags = FpFlags(1 << 1);
    pub const UNDER: FpFlags = FpFlags(1 << 2);
    pub const INVALID: FpFlags = FpFlags(1 << 3);

    pub const fn from_bits(bits: u8) -> Self {
        FpFlags(bits & 0x0f)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: FpFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    pub fn insert(&mut self, other: FpFlags) {
        self.0 |= other.0;
    }

    pub const fn union(self, other: FpFlags) -> Self {
        FpFlags(self.0 | other.0)
    }

    pub const fn label(self) -> &'static str {
        if self.contains(Self::INVALID) {
            "invalid value"
        } else if self.contains(Self::DIVIDE) {
            "divide by zero"
        } else if self.contains(Self::OVER) {
            "overflow"
        } else if self.contains(Self::UNDER) {
            "underflow"
        } else {
            "floating-point error"
        }
    }
}

impl fmt::Display for FpFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return write!(f, "none");
        }
        let mut first = true;
        for (flag, name) in [
            (Self::DIVIDE, "divide"),
            (Self::OVER, "over"),
            (Self::UNDER, "under"),
            (Self::INVALID, "invalid"),
        ] {
            if self.contains(flag) {
                if !first {
                    write!(f, "|")?;
                }
                write!(f, "{name}")?;
                first = false;
            }
        }
        Ok(())
    }
}

/// How an active floating-point error category is handled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrAction {
    Ignore,
    Warn,
    Raise,
    Print,
    Call,
}

impl ErrAction {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "ignore" => ErrAction::Ignore,
            "warn" => ErrAction::Warn,
            "raise" => ErrAction::Raise,
            "print" => ErrAction::Print,
            "call" => ErrAction::Call,
            _ => return Err(Error::InvalidValue),
        })
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ErrAction::Ignore => "ignore",
            ErrAction::Warn => "warn",
            ErrAction::Raise => "raise",
            ErrAction::Print => "print",
            ErrAction::Call => "call",
        }
    }
}

/// Per-thread floating-point error policy matching NumPy 2 defaults (`warn` for divide/over/invalid,
/// `ignore` for underflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ErrState {
    pub divide: ErrAction,
    pub over: ErrAction,
    pub under: ErrAction,
    pub invalid: ErrAction,
}

impl Default for ErrState {
    fn default() -> Self {
        ErrState {
            divide: ErrAction::Warn,
            over: ErrAction::Warn,
            under: ErrAction::Ignore,
            invalid: ErrAction::Warn,
        }
    }
}

impl ErrState {
    /// Action configured for a single flag.
    pub fn action_for(&self, flag: FpFlags) -> ErrAction {
        if flag.contains(FpFlags::INVALID) {
            self.invalid
        } else if flag.contains(FpFlags::DIVIDE) {
            self.divide
        } else if flag.contains(FpFlags::OVER) {
            self.over
        } else if flag.contains(FpFlags::UNDER) {
            self.under
        } else {
            ErrAction::Ignore
        }
    }
}

/// A recorded floating-point warning or callback event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FpEvent {
    pub flags: FpFlags,
    pub action: ErrAction,
    pub op: String,
    pub message: String,
}

thread_local! {
    static STATE: Cell<ErrState> = Cell::new(ErrState::default());
    static CAPTURE_EVENTS: Cell<bool> = const { Cell::new(false) };
    static EVENTS: RefCell<Vec<FpEvent>> = const { RefCell::new(Vec::new()) };
}

/// Returns the current thread's floating-point error policy.
pub fn get_err() -> ErrState {
    STATE.get()
}

/// Sets the current thread's floating-point error policy and returns the previous one.
pub fn set_err(state: ErrState) -> ErrState {
    STATE.replace(state)
}

/// Runs `f` with `state` active on this thread, restoring the previous policy even on panic.
pub fn with_errstate<R>(state: ErrState, f: impl FnOnce() -> R) -> R {
    struct Guard(ErrState);
    impl Drop for Guard {
        fn drop(&mut self) {
            STATE.set(self.0);
        }
    }
    let _guard = Guard(set_err(state));
    f()
}

/// Runs `f` while capturing emitted floating-point warnings/call events on this thread instead of
/// printing them to stderr, returning `(result, events)`.
pub fn capture_events<R>(f: impl FnOnce() -> R) -> (R, Vec<FpEvent>) {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            CAPTURE_EVENTS.set(self.0);
        }
    }
    EVENTS.with(|e| e.borrow_mut().clear());
    let _guard = Guard(CAPTURE_EVENTS.replace(true));
    let out = f();
    let events = EVENTS.with(|e| std::mem::take(&mut *e.borrow_mut()));
    (out, events)
}

/// Reports raised `flags` for `op` according to the current thread's [`ErrState`].
pub fn report(flags: FpFlags, op: &str) -> Result<()> {
    if flags.is_empty() {
        return Ok(());
    }
    let state = get_err();
    for (flag, action) in [
        (FpFlags::DIVIDE, state.divide),
        (FpFlags::OVER, state.over),
        (FpFlags::UNDER, state.under),
        (FpFlags::INVALID, state.invalid),
    ] {
        if !flags.contains(flag) {
            continue;
        }
        let msg = format!("{} encountered in {op}", flag.label());
        match action {
            ErrAction::Ignore => {}
            ErrAction::Raise => return Err(Error::FloatingPointError(flag)),
            ErrAction::Warn | ErrAction::Call => {
                if CAPTURE_EVENTS.get() {
                    EVENTS.with(|e| {
                        e.borrow_mut().push(FpEvent {
                            flags: flag,
                            action,
                            op: op.to_string(),
                            message: msg,
                        });
                    });
                } else {
                    eprintln!("RuntimeWarning: {msg}");
                }
            }
            ErrAction::Print => {
                if CAPTURE_EVENTS.get() {
                    EVENTS.with(|e| {
                        e.borrow_mut().push(FpEvent {
                            flags: flag,
                            action,
                            op: op.to_string(),
                            message: msg.clone(),
                        });
                    });
                } else {
                    eprintln!("Warning: {msg}");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_nested_errstate() {
        assert_eq!(get_err(), ErrState::default());
        let outer = ErrState {
            divide: ErrAction::Raise,
            over: ErrAction::Ignore,
            under: ErrAction::Warn,
            invalid: ErrAction::Ignore,
        };
        with_errstate(outer, || {
            assert_eq!(get_err(), outer);
            let inner = ErrState {
                divide: ErrAction::Ignore,
                ..outer
            };
            with_errstate(inner, || {
                assert_eq!(get_err(), inner);
                assert!(report(FpFlags::DIVIDE, "divide").is_ok());
            });
            assert_eq!(get_err(), outer);
            let err = report(FpFlags::DIVIDE, "divide").unwrap_err();
            assert_eq!(err, Error::FloatingPointError(FpFlags::DIVIDE));
        });
        assert_eq!(get_err(), ErrState::default());
    }

    #[test]
    fn panic_restores_previous_state() {
        let custom = ErrState {
            divide: ErrAction::Raise,
            ..ErrState::default()
        };
        let res = std::panic::catch_unwind(|| {
            with_errstate(custom, || panic!("boom"));
        });
        assert!(res.is_err());
        assert_eq!(get_err(), ErrState::default());
    }

    #[test]
    fn captures_warnings_and_suppresses_ignored() {
        let (_, events) = capture_events(|| {
            report(FpFlags::UNDER, "mul").unwrap();
            report(FpFlags::OVER, "exp").unwrap();
        });
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].flags, FpFlags::OVER);
        assert_eq!(events[0].message, "overflow encountered in exp");
    }
}
