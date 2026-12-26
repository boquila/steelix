//! A logical block has sixteen channels regardless of physical register
//! width. This keeps transposes, masks and packed BF16 layouts identical.
pub(super) const NARROW: bool = true;
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub(super) use avx2::*;
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "aarch64")]
pub(super) use arm::*;
