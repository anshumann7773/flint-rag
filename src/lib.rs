//! Flint answers questions about your documents. Every part is in this folder, and nothing is imported.

pub mod bert;
pub mod bm25;
pub mod bpe;
pub mod chunk;
pub mod convert;
pub mod gguf;
pub mod hnsw;
pub mod json;
pub mod layout;
pub mod math;
pub mod pdf;
pub mod pool;
pub mod qwen;
pub mod rag;
pub mod simd;
pub mod stem;
pub mod tensor;
pub mod wordpiece;

#[cfg(target_family = "wasm")]
pub mod wasm;

pub type Result<T> = std::result::Result<T, String>;
