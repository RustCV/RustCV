//! Pure-Rust video container demuxers and muxers (RIFF/AVI, ISO BMFF/MP4, and image sequences).
//!
//! Both [`AviDemuxer`]/[`AviMuxer`] and [`Mp4Demuxer`]/[`Mp4Muxer`] operate generically over
//! `std::io::Read + Seek` and `std::io::Write + Seek`, allowing direct in-memory usage via
//! `std::io::Cursor` (for unit tests, Miri verification, and fuzzing) as well as file-backed I/O.

pub mod avi;
pub mod mp4;
pub mod sequence;

pub use avi::{AviDemuxer, AviMuxer};
pub use mp4::{Mp4Demuxer, Mp4Muxer};
pub use sequence::{ImageSequenceReader, ImageSequenceWriter};
