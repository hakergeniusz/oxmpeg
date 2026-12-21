#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unsafe_code)]
#![allow(rustdoc::broken_intra_doc_links)]

#[cfg(has_asm)]
pub mod asm_dispatch;
#[cfg(has_asm)]
pub mod asm_ffi;

pub mod cabac;
pub mod cabac_tables;
pub mod cavlc;
pub mod cavlc_tables;
pub mod conceal;
pub mod deblock;
pub mod decoder;
pub mod dequant;
pub mod direct;
pub mod dpb;
pub mod fmo;
pub mod hires;
pub mod idct;
pub mod intra_pred;
pub mod mb;
pub mod mc;
pub mod mvpred;
pub mod nal;
pub mod pixel;
pub mod pps;
pub mod probe;
pub mod refs;
pub mod sei;
pub mod shared_picture;
pub mod slice;
pub mod sp;
pub mod sps;
pub mod tables;
pub mod thread_pool;
