use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;

use crate::types::{PointOffsetType, ScoredPointOffset};

/// A check that tests whether points satisfy a condition.
pub trait ConditionChecker {
    type Error;

    fn check(&self, point_id: PointOffsetType) -> Result<bool, Self::Error>;

    /// Same as [`Self::check`] but ignoring errors.
    fn check_infallible(&self, point_id: PointOffsetType) -> bool {
        // This method is a workaround to keep the performance on-par.
        // It's faster to do `.unwrap_or(false)` *inside* the trait method
        // because the compiler can't inline `&dyn Trait` methods.
        //
        // TODO(uio): remove this method and handle errors properly.
        self.check(point_id).unwrap_or(false)
    }

    /// Rearranges ids in-place, separating those that satisfy the condition
    /// from those that don't.
    ///
    /// [Select] controls whether the left side should contain the matching or
    /// non-matching ids.
    /// [Rest] controls whether the right side should be written.
    /// Returns the partition point (aka the length of the left side).
    ///
    /// Example (condition - whether the id is even):
    ///
    /// Input:             [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 23, 25]
    ///
    /// [Select::Match]    [10, 12, 14, 16, 18, 11, 13, 15, 17, 19, 21, 23, 25]
    /// [Rest::Keep]       └──────────────────┘└──────────────────────────────┘
    ///                     left: match         right: non-match
    ///
    /// [Select::NonMatch] [11, 13, 15, 17, 19, 21, 23, 25, 10, 12, 14, 16, 18]
    /// [Rest::Keep]       └──────────────────────────────┘└──────────────────┘
    ///                     left: non-match                 right: match
    ///
    /// [Select::Match]    [10, 12, 14, 16, 18, ??, ??, ??, ??, ??, ??, ??, ??]
    /// [Rest::Drop]       └──────────────────┘└──────────────────────────────┘
    ///                     left: match         right: unspecified
    ///
    /// [Select::NonMatch] [11, 13, 15, 17, 19, 21, 23, 25, ??, ??, ??, ??, ??]
    /// [Rest::Drop]       └──────────────────────────────┘└──────────────────┘
    ///                     left: non-match                 right: unspecified
    fn check_batched<K: CheckItem>(
        &mut self,
        ids: &mut [K],
        select: Select,
        rest: Rest,
    ) -> Result<usize, Self::Error>
    where
        Self: Sized,
    {
        partition_batched(ids, select, rest, |id| self.check(id))
    }
}

/// See [`ConditionChecker::check_batched`].
pub trait CheckItem: Copy + fmt::Debug {
    fn point_id(self) -> PointOffsetType;
}

impl CheckItem for PointOffsetType {
    fn point_id(self) -> PointOffsetType {
        self
    }
}

impl CheckItem for ScoredPointOffset {
    fn point_id(self) -> PointOffsetType {
        self.idx
    }
}

/// See [`ConditionChecker::check_batched`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Select {
    Match,
    NonMatch,
}

/// See [`ConditionChecker::check_batched`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rest {
    Keep,
    Drop,
}

impl Select {
    #[inline(always)]
    pub const fn is_match(self) -> bool {
        matches!(self, Select::Match)
    }
}

/// The default implementation of [`ConditionChecker::check_batched`].
fn partition_batched<K: CheckItem, E>(
    ids: &mut [K],
    select: Select,
    rest: Rest,
    mut pred: impl FnMut(PointOffsetType) -> Result<bool, E>,
) -> Result<usize, E> {
    match rest {
        Rest::Keep => {
            let mut lo = 0;
            let mut hi = ids.len();
            loop {
                while lo < hi && pred(ids[lo].point_id())? == select.is_match() {
                    lo += 1;
                }
                while lo < hi && pred(ids[hi - 1].point_id())? != select.is_match() {
                    hi -= 1;
                }
                if lo >= hi {
                    break;
                }
                ids.swap(lo, hi - 1);
                lo += 1;
                hi -= 1;
            }
            Ok(lo)
        }
        Rest::Drop => {
            let mut w = 0;
            for i in 0..ids.len() {
                let id = ids[i];
                if pred(id.point_id())? == select.is_match() {
                    if w != i {
                        ids[w] = id;
                    }
                    w += 1;
                }
            }
            Ok(w)
        }
    }
}

/// A checker that ignores the point and always returns the same value.
pub struct ConstantConditionChecker<E>(bool, PhantomData<E>);

impl<E> ConstantConditionChecker<E> {
    pub const MATCH_NONE: Self = Self(false, PhantomData);

    pub const MATCH_ALL: Self = Self(true, PhantomData);

    pub const fn new(value: bool) -> Self {
        ConstantConditionChecker(value, PhantomData)
    }
}

impl<E> ConditionChecker for ConstantConditionChecker<E> {
    type Error = E;

    fn check(&self, _point_id: PointOffsetType) -> Result<bool, E> {
        Ok(self.0)
    }

    fn check_batched<K: CheckItem>(
        &mut self,
        ids: &mut [K],
        select: Select,
        _rest: Rest,
    ) -> Result<usize, E> {
        // Every id is on the same side, so no rearrangement is needed.
        Ok(if self.0 == select.is_match() {
            ids.len()
        } else {
            0
        })
    }
}

/// A helper struct for partitioning a slice in-place.
///
/// ```text
/// | left | vacant | remaining | right |
/// ^      ^        ^           ^       ^
/// 0      left     read        right   data.len()
/// ```
///
/// Invariant: 0 ≤ left ≤ read ≤ right ≤ data.len().
pub struct Partitioner<'a, T> {
    data: &'a [Cell<T>],
    /// How many values have been written to the left side.
    left: Cell<usize>,
    /// How many values have been read from the input.
    read: Cell<usize>,
    /// Index of the first value on the right side.
    right: Cell<usize>,
}

impl<'a, T: Copy> Partitioner<'a, T> {
    pub fn new(data: &'a mut [T]) -> Self {
        let len = data.len();
        Self {
            data: Cell::from_mut(data).as_slice_of_cells(),
            left: Cell::new(0),
            read: Cell::new(0),
            right: Cell::new(len),
        }
    }

    /// Reads a single element. Moves the read pointer forward.
    pub fn read(&self) -> Option<T> {
        if self.read.get() < self.right.get() {
            let value = self.data[self.read.get()].get();
            self.read.set(self.read.get() + 1);
            Some(value)
        } else {
            None
        }
    }

    /// Writes a single element to either the left or right side.
    ///
    /// Panics if you try to write past the read pointer.
    pub fn write(&self, value: T, is_left: bool) {
        if self.left.get() >= self.read.get() {
            debug_assert!(false);
            return;
        }
        if is_left {
            self.data[self.left.get()].set(value);
            self.left.set(self.left.get() + 1);
        } else {
            if self.read.get() < self.right.get() {
                let last_remaining = self.data[self.right.get() - 1].get();
                self.data[self.read.get() - 1].set(last_remaining);
                self.read.set(self.read.get() - 1);
                self.data[self.right.get() - 1].set(value);
                self.right.set(self.right.get() - 1);
            } else {
                self.data[self.read.get() - 1].set(value);
                self.read.set(self.read.get() - 1);
                self.right.set(self.right.get() - 1);
            }
        }
    }

    /// A convenience adapter - returns an iterator that calls [`Self::read()`]
    /// on each iteration.
    pub fn iter(&self) -> PartitionerIter<'_, T> {
        PartitionerIter(self)
    }

    /// "I'm done reading. Where is the partition point?"
    ///
    /// Panics if you haven't read all the elements yet.
    pub fn finish(&self) -> usize {
        debug_assert_eq!(self.left.get(), self.read.get());
        debug_assert_eq!(self.read.get(), self.right.get());
        self.left.get()
    }
}

pub struct PartitionerIter<'a, T>(&'a Partitioner<'a, T>);

impl<T: Copy> Iterator for PartitionerIter<'_, T> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.read()
    }
}
